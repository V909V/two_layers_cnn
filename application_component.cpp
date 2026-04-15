#include <iostream>
#include <vector>
#include <fstream>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <iomanip>
#include <map>

#include "experimental/xrt_bo.h"
#include "experimental/xrt_device.h"
#include "experimental/xrt_kernel.h"

constexpr int HW_FILTERS_PER_TILE = 8;
constexpr int CH_TILE             = 16;
constexpr int PADDING             = 1;
constexpr int K                   = 3;

struct out_vec_t  { short data[HW_FILTERS_PER_TILE]; };
struct vec_t_host { short data[CH_TILE];             };

struct LayerConfig {
    int  id;
    int  in_ch, out_f, h, w;
    bool needs_pool;
    size_t weights_size_bytes;
    size_t output_size_bytes;
    bool save_for_skip;
    int  skip_route_to;
};

const std::vector<LayerConfig> YOLOV3_TINY_SCHEDULE = {
    {  0,  3, 16, 416, 416, true, 16* 3*K*K*2, 210*210*1*sizeof(vec_t_host), false, -1 },
    {  1, 16, 32, 208, 208, true, 32*16*K*K*2, 106*106*2*sizeof(vec_t_host), false, -1 }
};

// =======================================================================
// WeightFormatter
//
// HLS kernel reads weights via load_weights_brick:
//   weights_flat[f * ch_tiles*K*K + ch_t * K*K + r*K + c]
// Each address = one vec_t = CH_TILE shorts, lane ch_off = channel offset.
//
// Required flat short layout: [f][ch_t][r][c][ch_off]   <-- ch_off innermost
// =======================================================================
class WeightFormatter {
public:
    static std::vector<short> convert_to_hls_format(const short* flat_weights,
                                                     int out_f, int in_ch) {
        int padded_in_ch = ((in_ch + CH_TILE - 1) / CH_TILE) * CH_TILE;
        int ch_tiles     = padded_in_ch / CH_TILE;
        int total_elems  = out_f * ch_tiles * K * K * CH_TILE;

        std::vector<short> hls_weights(total_elems, 0);

        for (int f = 0; f < out_f; f++) {
            for (int ch_t = 0; ch_t < ch_tiles; ch_t++) {
                for (int r = 0; r < K; r++) {
                    for (int c = 0; c < K; c++) {
                        for (int ch_off = 0; ch_off < CH_TILE; ch_off++) {
                            int ch  = ch_t * CH_TILE + ch_off;
                            int dst = (((f * ch_tiles + ch_t) * K + r) * K + c)
                                      * CH_TILE + ch_off;
                            if (ch < in_ch) {
                                int src = ((f * in_ch + ch) * K + r) * K + c;
                                hls_weights[dst] = flat_weights[src];
                            }
                        }
                    }
                }
            }
        }
        return hls_weights;
    }
};

class WeightManager {
public:
    std::vector<xrt::bo> layer_weight_bos;

    void load(xrt::device& device, const std::vector<LayerConfig>& schedule,
              int gid, const std::vector<short>& flat_weights_data) {
        size_t file_offset = 0;
        for (const auto& layer : schedule) {
            size_t raw_count = layer.weights_size_bytes / sizeof(short);
            std::vector<short> layer_flat(
                flat_weights_data.begin() + file_offset,
                flat_weights_data.begin() + file_offset + raw_count);

            std::vector<short> hls_fmt = WeightFormatter::convert_to_hls_format(
                layer_flat.data(), layer.out_f, layer.in_ch);

            size_t fmt_bytes = hls_fmt.size() * sizeof(short);
            xrt::bo bo = xrt::bo(device, fmt_bytes, gid);
            auto ptr = bo.map<short*>();
            std::memcpy(ptr, hls_fmt.data(), fmt_bytes);
            bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);

            layer_weight_bos.push_back(std::move(bo));
            file_offset += raw_count;
        }
    }

    xrt::bo& get(int layer_id) { return layer_weight_bos[layer_id]; }
};

class MemoryManager {
private:
    std::map<int, xrt::bo*> layer_buffers;
    xrt::bo &buf_raw, &buf_a, &buf_b, &history_buf;
    int ping_pong_state = 0;

public:
    MemoryManager(xrt::bo& raw, xrt::bo& a, xrt::bo& b, xrt::bo& h)
        : buf_raw(raw), buf_a(a), buf_b(b), history_buf(h) {
        for (int i = 0; i < 30; i++) layer_buffers[i] = nullptr;
    }

    xrt::bo* get_raw_fpga_output_buffer() { return &buf_raw; }

    xrt::bo* allocate_clean_input_buffer(const LayerConfig& layer) {
        xrt::bo* clean_buf;
        if (layer.save_for_skip) {
            clean_buf = &history_buf;
        } else {
            clean_buf = (ping_pong_state % 2 == 0) ? &buf_b : &buf_a;
            ping_pong_state++;
        }
        layer_buffers[layer.id] = clean_buf;
        return clean_buf;
    }

    xrt::bo* get_layer_output(int layer_id) { return layer_buffers[layer_id];     }
    xrt::bo* get_layer_input (int layer_id) { return layer_buffers[layer_id - 1]; }
};

class YOLOEngine {
private:
    xrt::device device;
    xrt::kernel kernel;
    xrt::bo buf_raw, buf_a, buf_b, history_buf, input_bo;
    WeightManager weight_mgr;
    MemoryManager mem_mgr;

public:
    YOLOEngine(const std::string& xclbin, const std::string& weights_file)
        : device(0), mem_mgr(buf_raw, buf_a, buf_b, history_buf) {

        auto uuid = device.load_xclbin(xclbin);
        kernel    = xrt::kernel(device, uuid, "cnn_accel");

        size_t max_raw   = 418 * 418 * (32 / HW_FILTERS_PER_TILE) * sizeof(out_vec_t);
        buf_raw          = xrt::bo(device, max_raw,   kernel.group_id(0));

        size_t max_clean = 210 * 210 * (32 / CH_TILE) * sizeof(vec_t_host);
        buf_a            = xrt::bo(device, max_clean, kernel.group_id(0));
        buf_b            = xrt::bo(device, max_clean, kernel.group_id(0));
        history_buf      = xrt::bo(device, max_clean, kernel.group_id(0));

        size_t input_size = 418 * 418 * sizeof(vec_t_host);
        input_bo = xrt::bo(device, input_size, kernel.group_id(0));

        std::ifstream wf(weights_file, std::ios::binary | std::ios::ate);
        if (!wf) throw std::runtime_error("Cannot open weights file.");
        size_t file_size = wf.tellg();
        wf.seekg(0);
        std::vector<short> weights_data(file_size / sizeof(short));
        wf.read(reinterpret_cast<char*>(weights_data.data()), file_size);
        wf.close();

        weight_mgr.load(device, YOLOV3_TINY_SCHEDULE, kernel.group_id(1), weights_data);
    }

    void apply_padding(const short* input_raw) {
        int pad_w = 418;
        auto ptr  = reinterpret_cast<vec_t_host*>(input_bo.map<char*>());
        std::memset(ptr, 0, 418 * 418 * sizeof(vec_t_host));

        for (int r = 0; r < 416; r++) {
            for (int c = 0; c < 416; c++) {
                int dst_idx = (r + PADDING) * pad_w + (c + PADDING);
                for (int ch = 0; ch < 3; ch++) {
                    ptr[dst_idx].data[ch] = input_raw[(r * 416 + c) * 3 + ch];
                }
            }
        }
        input_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }

    void reshape_and_interleave(int layer_id, xrt::bo* raw_fpga_out, xrt::bo* clean_in) {
        const auto& layer = YOLOV3_TINY_SCHEDULE[layer_id];

        int in_h  = layer.h;
        int in_w  = layer.w;
        int out_h = layer.needs_pool ? in_h / 2 : in_h;
        int out_w = layer.needs_pool ? in_w / 2 : in_w;
        int pad_h = out_h + 2 * PADDING;
        int pad_w = out_w + 2 * PADDING;

        int num_src_tiles = layer.out_f / HW_FILTERS_PER_TILE;
        int ch_tiles      = layer.out_f / CH_TILE;

        raw_fpga_out->sync(XCL_BO_SYNC_BO_FROM_DEVICE);

        auto src_ptr = reinterpret_cast<out_vec_t* >(raw_fpga_out->map<char*>());
        auto dst_ptr = reinterpret_cast<vec_t_host*>(clean_in->map<char*>());

        std::memset(dst_ptr, 0, pad_h * pad_w * ch_tiles * sizeof(vec_t_host));

        for (int tile = 0; tile < num_src_tiles; tile++) {
            for (int r = 0; r < out_h; r++) {
                for (int c = 0; c < out_w; c++) {
                    int src_r   = layer.needs_pool ? r * 2 : r;
                    int src_c   = layer.needs_pool ? c * 2 : c;
                    int src_idx = tile * (in_h * in_w) + src_r * in_w + src_c;

                    out_vec_t raw_val = src_ptr[src_idx];

                    int dst_r = r + PADDING;
                    int dst_c = c + PADDING;

                    for (int f = 0; f < HW_FILTERS_PER_TILE; f++) {
                        int global_ch = tile * HW_FILTERS_PER_TILE + f;
                        int vec_idx   = (dst_r * pad_w + dst_c) * ch_tiles
                                        + (global_ch / CH_TILE);
                        int offset    = global_ch % CH_TILE;
                        dst_ptr[vec_idx].data[offset] = raw_val.data[f];
                    }
                }
            }
        }
        clean_in->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }

    void execute_layer(const LayerConfig& layer) {
        std::cout << "[LAYER " << layer.id << "] Running ("
                  << layer.in_ch << " ch -> " << layer.out_f << " f)..." << std::endl;

        xrt::bo* in_bo   = (layer.id == 0) ? &input_bo
                                            : mem_mgr.get_layer_output(layer.id - 1);
        xrt::bo* raw_out = mem_mgr.get_raw_fpga_output_buffer();
        xrt::bo& w_bo    = weight_mgr.get(layer.id);

        int eff_in_ch = (layer.in_ch < CH_TILE) ? CH_TILE : layer.in_ch;

        xrt::run run(kernel);
        run.set_arg(0, *in_bo);
        run.set_arg(1,  w_bo);
        run.set_arg(2, *raw_out);
        run.set_arg(3, layer.out_f);
        run.set_arg(4, layer.h + 2 * PADDING);
        run.set_arg(5, layer.w + 2 * PADDING);
        run.set_arg(6, eff_in_ch);
        run.start();
        run.wait();
    }

    void run_inference(const short* input_data) {
        auto t0 = std::chrono::high_resolution_clock::now();
        apply_padding(input_data);

        for (size_t i = 0; i < YOLOV3_TINY_SCHEDULE.size(); i++) {
            const auto& layer = YOLOV3_TINY_SCHEDULE[i];
            execute_layer(layer);
            xrt::bo* clean_in = mem_mgr.allocate_clean_input_buffer(layer);
            reshape_and_interleave(layer.id, mem_mgr.get_raw_fpga_output_buffer(), clean_in);
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        std::cout << "\n[SUCCESS] Inference time: "
                  << std::chrono::duration<double>(t1 - t0).count() << " sec" << std::endl;
    }

    xrt::bo* get_raw_output_buf() { return &buf_raw; }
};

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: ./app_component <xclbin> <input.bin> <weights.bin>" << std::endl;
        return 1;
    }
    try {
        YOLOEngine engine(argv[1], argv[3]);

        std::ifstream inf(argv[2], std::ios::binary | std::ios::ate);
        if (!inf) throw std::runtime_error("Cannot open input file.");
        size_t in_size = inf.tellg();
        inf.seekg(0);
        std::vector<short> input_data(in_size / sizeof(short));
        inf.read(reinterpret_cast<char*>(input_data.data()), in_size);
        inf.close();

        engine.run_inference(input_data.data());

        // buf_raw already synced inside reshape_and_interleave
        auto raw_ptr = reinterpret_cast<short*>(engine.get_raw_output_buf()->map<char*>());

        // ----------------------------------------------------------------
        // Index 38-47 straddles the expected first non-zero at index 40.
        // Python golden model: [38]=0 [39]=0 [40..47]=48
        // ----------------------------------------------------------------
        std::cout << "\n[DEBUG] Shorts at index 38-47:" << std::endl;
        for (int i = 38; i < 48; i++) {
            std::cout << "  [" << i << "] = " << raw_ptr[i] << std::endl;
        }

        std::cout << "\n[DEBUG] First non-zero (search first 5000 shorts):" << std::endl;
        bool found = false;
        for (int i = 0; i < 5000; i++) {
            if (raw_ptr[i] != 0) {
                std::cout << "  First non-zero at index " << i
                          << " = " << raw_ptr[i] << std::endl;
                found = true;
                break;
            }
        }
        if (!found) std::cout << "  All zeros in first 5000 shorts." << std::endl;

        // ----------------------------------------------------------------
        // Pixel (r=0, c=5) tile 0 — all 8 filters.
        // Python golden: 48 48 48 48 48 48 48 48
        // ----------------------------------------------------------------
        std::cout << "\n[DEBUG] Pixel (r=0,c=5) tile 0 — 8 filters "
                     "(Python: 48 48 48 48 48 48 48 48):" << std::endl;
        for (int i = 40; i < 48; i++) {
            std::cout << raw_ptr[i] << " ";
        }
        std::cout << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "[FATAL ERROR] " << e.what() << std::endl;
        return 1;
    }
    return 0;
}