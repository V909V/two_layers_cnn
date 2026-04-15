#include <hls_stream.h>
#include <ap_int.h>

#define MAX_IMG_W 418
#define MAX_CH_IN 32
#define CH_TILE 16
#define FILTERS_PER_TILE 8
#define K 3

// --- AREA VS TIME KNOB ---
// F_UNROLL 4 = 576 DSPs, 2-cycle hardware FSM
#define F_UNROLL 4
#define F_GROUPS (FILTERS_PER_TILE / F_UNROLL)
// -------------------------

typedef ap_int<16> data_t;
typedef ap_int<32> acc_t;
typedef ap_uint<256> vec_t;       // 16 channels packed
typedef ap_uint<128> out_vec_t;   // 8 filters packed

struct pixel_t { data_t ch[CH_TILE]; };
struct conv_t  { data_t f[FILTERS_PER_TILE]; };

// ---------------------------------------------------------------------------
// load_weights_brick
// Reads weight vectors from DDR into on-chip BRAM/LUTRAM for one filter tile
// (f_base .. f_base+FILTERS_PER_TILE-1).
// ---------------------------------------------------------------------------
void load_weights_brick(vec_t *weights_flat,
                        data_t weights[FILTERS_PER_TILE][MAX_CH_IN/CH_TILE][CH_TILE][K][K],
                        int f_base, int in_channels) {
#pragma HLS INLINE off
    int ch_tiles        = in_channels / CH_TILE;
    int vecs_per_filter = ch_tiles * K * K;

    for (int f = 0; f < FILTERS_PER_TILE; f++) {
        int filter_global_idx = f_base + f;
        int base_offset       = filter_global_idx * vecs_per_filter;

        for (int ch_t = 0; ch_t < ch_tiles; ch_t++) {
            for (int r = 0; r < K; r++) {
                for (int c = 0; c < K; c++) {
#pragma HLS PIPELINE II=1
                    vec_t w_vec = weights_flat[base_offset + (ch_t * K * K) + (r * K) + c];
                    for (int t = 0; t < CH_TILE; t++) {
#pragma HLS UNROLL
                        weights[f][ch_t][t][r][c] = w_vec.range(t*16+15, t*16);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// load_image_brick
// Streams the full padded image from DDR into pix_stream,
// one pixel_t (=1 CH_TILE-wide slice) per cycle.
// ---------------------------------------------------------------------------
void load_image_brick(vec_t *image, hls::stream<pixel_t> &pix_stream,
                      int img_height, int img_width, int in_channels) {
#pragma HLS INLINE off
    int ch_tiles = in_channels / CH_TILE;
    for (int r = 0; r < img_height; r++) {
        for (int c = 0; c < img_width; c++) {
            for (int ch_t = 0; ch_t < ch_tiles; ch_t++) {
#pragma HLS PIPELINE II=1
                vec_t v = image[(r * img_width + c) * ch_tiles + ch_t];
                pixel_t p;
                for (int t = 0; t < CH_TILE; t++) {
#pragma HLS UNROLL
                    p.ch[t] = v.range(t*16+15, t*16);
                }
                pix_stream.write(p);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// conv_engine
// Flattened-state-machine sliding-window convolution.
// Maintains II=1 by interleaving channel-tile reads with filter-group MACs.
//
// Output: one conv_t per valid output pixel (r>=2, c>=2).
// Total output: (img_height-2) * (img_width-2) conv_t elements.
//
// NOTE: Pooling/downsampling has been removed from the HLS kernel entirely.
//       Stride-2 subsampling is performed in the host (reshape_and_interleave).
// ---------------------------------------------------------------------------
void conv_engine(hls::stream<pixel_t> &pix_stream, hls::stream<conv_t> &conv_stream,
                 data_t weights[FILTERS_PER_TILE][MAX_CH_IN/CH_TILE][CH_TILE][K][K],
                 int img_height, int img_width, int in_channels) {
#pragma HLS INLINE off

    // Line buffers: CH_TILE x ch_tiles x width — partitioned on dim1 (CH_TILE)
    // to allow concurrent access across channel offsets.
    data_t linebuf1[CH_TILE][MAX_CH_IN/CH_TILE][MAX_IMG_W];
    data_t linebuf2[CH_TILE][MAX_CH_IN/CH_TILE][MAX_IMG_W];
    data_t window  [CH_TILE][MAX_CH_IN/CH_TILE][K][K];

#pragma HLS ARRAY_PARTITION variable=linebuf1 complete dim=1
#pragma HLS ARRAY_PARTITION variable=linebuf2 complete dim=1
#pragma HLS BIND_STORAGE    variable=linebuf1 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE    variable=linebuf2 type=ram_2p impl=bram

    // dim=2 (ch_t) is NOT partitioned — treated as RAM address to avoid MUX explosion.
#pragma HLS ARRAY_PARTITION variable=window complete dim=1
#pragma HLS ARRAY_PARTITION variable=window complete dim=3
#pragma HLS ARRAY_PARTITION variable=window complete dim=4
#pragma HLS BIND_STORAGE    variable=window type=ram_2p impl=lutram

    for (int r = 0; r < img_height; r++) {
        for (int c = 0; c < img_width; c++) {

            acc_t acc_sum[FILTERS_PER_TILE];
#pragma HLS ARRAY_PARTITION variable=acc_sum complete dim=1
            for (int f = 0; f < FILTERS_PER_TILE; f++) {
#pragma HLS UNROLL
                acc_sum[f] = 0;
            }

            int total_steps = (in_channels / CH_TILE) * F_GROUPS;

            for (int step = 0; step < total_steps; step++) {
#pragma HLS PIPELINE II=1
                int ch_t = step / F_GROUPS;
                int fg   = step % F_GROUPS;

                // Read one channel-tile slice from stream at the first F_GROUP step
                if (fg == 0) {
                    pixel_t p = pix_stream.read();
                    for (int t = 0; t < CH_TILE; t++) {
#pragma HLS UNROLL
                        // Shift window columns left, insert new column on right
                        for (int i = 0; i < K; i++) {
                            window[t][ch_t][i][0] = window[t][ch_t][i][1];
                            window[t][ch_t][i][1] = window[t][ch_t][i][2];
                        }
                        window[t][ch_t][0][2] = linebuf2[t][ch_t][c];
                        window[t][ch_t][1][2] = linebuf1[t][ch_t][c];
                        window[t][ch_t][2][2] = p.ch[t];

                        linebuf2[t][ch_t][c]  = linebuf1[t][ch_t][c];
                        linebuf1[t][ch_t][c]  = p.ch[t];
                    }
                }

                // Accumulate MAC for F_UNROLL filters in this filter group
                if (r >= 2 && c >= 2) {
                    for (int fu = 0; fu < F_UNROLL; fu++) {
#pragma HLS UNROLL
                        int f = fg * F_UNROLL + fu;
                        acc_t cycle_sum = 0;
                        for (int t = 0; t < CH_TILE; t++) {
#pragma HLS UNROLL
                            cycle_sum +=
                                window[t][ch_t][0][0] * weights[f][ch_t][t][0][0] +
                                window[t][ch_t][0][1] * weights[f][ch_t][t][0][1] +
                                window[t][ch_t][0][2] * weights[f][ch_t][t][0][2] +
                                window[t][ch_t][1][0] * weights[f][ch_t][t][1][0] +
                                window[t][ch_t][1][1] * weights[f][ch_t][t][1][1] +
                                window[t][ch_t][1][2] * weights[f][ch_t][t][1][2] +
                                window[t][ch_t][2][0] * weights[f][ch_t][t][2][0] +
                                window[t][ch_t][2][1] * weights[f][ch_t][t][2][1] +
                                window[t][ch_t][2][2] * weights[f][ch_t][t][2][2];
                        }
                        acc_sum[f] += cycle_sum;
                    }
                }
            } // step loop

            // Write one output pixel after warm-up rows/cols are complete.
            // ReLU applied here; result truncated to int16 (ap_int<16> wrap-around).
            if (r >= 2 && c >= 2) {
                conv_t out;
                for (int f = 0; f < FILTERS_PER_TILE; f++) {
#pragma HLS UNROLL
                    out.f[f] = (acc_sum[f] < 0) ? (data_t)0 : (data_t)acc_sum[f];
                }
                conv_stream.write(out);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// store_output_brick
// Packs FILTERS_PER_TILE filter values per pixel into a 128-bit out_vec_t
// and writes them to DDR in tile-major order:
//
//   output[ f_tile_idx * (out_h * out_w) + r * out_w + c ]
//
// where out_h = img_height - 2, out_w = img_width - 2.
//
// CHANGE FROM ORIGINAL: This function no longer reads from a pool_stream.
// It reads directly from conv_stream (full-resolution output).
// The host is responsible for stride-2 downsampling.
// ---------------------------------------------------------------------------
void store_output_brick(out_vec_t *output, hls::stream<conv_t> &conv_stream,
                        int f_base, int img_height, int img_width) {
#pragma HLS INLINE off
    // Full conv output dimensions (no pooling)
    int out_h = img_height - 2;
    int out_w = img_width  - 2;

    int f_tile_idx  = f_base / FILTERS_PER_TILE;
    int tile_offset = f_tile_idx * (out_h * out_w);

    for (int r = 0; r < out_h; r++) {
        for (int c = 0; c < out_w; c++) {
#pragma HLS PIPELINE II=1
            conv_t p = conv_stream.read();
            out_vec_t packed = 0;
            for (int f = 0; f < FILTERS_PER_TILE; f++) {
#pragma HLS UNROLL
                packed.range(f*16+15, f*16) = p.f[f];
            }
            output[tile_offset + (r * out_w + c)] = packed;
        }
    }
}

// ---------------------------------------------------------------------------
// compute_brick
// DATAFLOW region: image load → conv+relu → store (3-stage pipeline).
//
// CHANGE FROM ORIGINAL: relu_pool stage removed. Data flows directly
// from conv_engine into store_output_brick.
// ---------------------------------------------------------------------------
void compute_brick(vec_t *image, out_vec_t *output,
                   data_t weights[FILTERS_PER_TILE][MAX_CH_IN/CH_TILE][CH_TILE][K][K],
                   int f_base, int img_height, int img_width, int in_channels) {
#pragma HLS DATAFLOW
    hls::stream<pixel_t> pix_stream;
    hls::stream<conv_t>  conv_stream;

    // pix_stream depth must absorb the F_GROUPS differential read rate
#pragma HLS STREAM variable=pix_stream  depth=64
#pragma HLS STREAM variable=conv_stream depth=8

    load_image_brick(image, pix_stream, img_height, img_width, in_channels);
    conv_engine(pix_stream, conv_stream, weights, img_height, img_width, in_channels);
    store_output_brick(output, conv_stream, f_base, img_height, img_width);
}

// ---------------------------------------------------------------------------
// cnn_accel (top-level kernel)
// Iterates over output filter tiles. For each tile:
//   1. Loads FILTERS_PER_TILE weight kernels from DDR.
//   2. Runs compute_brick (full image scan, conv+relu, store).
//
// The host calls this kernel once per layer. Downsampling (stride-2) is
// performed by the host after the kernel returns.
// ---------------------------------------------------------------------------
extern "C" void cnn_accel(vec_t *image, vec_t *weights_flat, out_vec_t *output,
                          int total_filters, int img_height, int img_width, int in_channels) {
#pragma HLS INTERFACE m_axi port=image        bundle=gmem0 depth=256
#pragma HLS INTERFACE m_axi port=weights_flat bundle=gmem1 depth=288
#pragma HLS INTERFACE m_axi port=output       bundle=gmem2 depth=128
#pragma HLS INTERFACE s_axilite port=total_filters
#pragma HLS INTERFACE s_axilite port=img_height
#pragma HLS INTERFACE s_axilite port=img_width
#pragma HLS INTERFACE s_axilite port=in_channels
#pragma HLS INTERFACE s_axilite port=return

    static data_t local_weights[FILTERS_PER_TILE][MAX_CH_IN/CH_TILE][CH_TILE][K][K];
#pragma HLS ARRAY_PARTITION variable=local_weights complete dim=1
#pragma HLS ARRAY_PARTITION variable=local_weights complete dim=3
#pragma HLS ARRAY_PARTITION variable=local_weights complete dim=4
#pragma HLS ARRAY_PARTITION variable=local_weights complete dim=5
#pragma HLS BIND_STORAGE    variable=local_weights type=ram_1p impl=lutram

    for (int f_base = 0; f_base < total_filters; f_base += FILTERS_PER_TILE) {
        load_weights_brick(weights_flat, local_weights, f_base, in_channels);
        compute_brick(image, output, local_weights, f_base, img_height, img_width, in_channels);
    }
}