// =============================================================================
// tb_cnn_accel.cpp — HLS C-Sim Testbench for cnn_accel (no-pool version)
//
// Architecture contract (must stay in sync with cnn_accel.cpp):
//   - Kernel outputs FULL-RESOLUTION conv+ReLU (no pooling in hardware).
//   - Output type: ap_uint<128>  (out_vec_t — 8 × int16 per pixel per tile).
//   - Output layout: [f_tile_idx * out_h * out_w + r * out_w + c]
//     where out_h = img_height - 2, out_w = img_width - 2.
//   - Downsampling (stride-2) is the HOST's job, not the kernel's.
//
// Testbench strategy:
//   - All weights set to 1  →  conv result = sum of all values in 3×3 window
//                              × CH_TILE (all channel lanes have the same value).
//   - Input filled with a simple pattern so expected values can be computed
//     by hand and checked automatically.
//   - Checks one interior pixel (guaranteed full 3×3 window, no border zeros)
//     and prints the full tile-0 output map.
// =============================================================================

#include <iostream>
#include <iomanip>
#include <ap_int.h>

// -----------------------------------------------------------------------
// Must match cnn_accel.cpp defines exactly
// -----------------------------------------------------------------------
#define CH_TILE          16
#define K                 3
#define FILTERS_PER_TILE  8

// -----------------------------------------------------------------------
// Test dimensions
//   TEST_HEIGHT / TEST_WIDTH : the *logical* (unpadded) feature map size.
//   The host adds PADDING=1 on each side before calling the kernel, so the
//   kernel sees (TEST_HEIGHT+2) × (TEST_WIDTH+2).
// -----------------------------------------------------------------------
#define TEST_FILTERS   32
#define TEST_IN_CH     16
#define TEST_HEIGHT    16
#define TEST_WIDTH     16

#define PADDING         1
#define HW_PAD_H       (TEST_HEIGHT + 2 * PADDING)   // 18
#define HW_PAD_W       (TEST_WIDTH  + 2 * PADDING)   // 18

// Full-resolution conv output (kernel skips first 2 rows/cols for line-buf warm-up)
#define OUT_H          (HW_PAD_H - 2)   // = TEST_HEIGHT = 16
#define OUT_W          (HW_PAD_W - 2)   // = TEST_WIDTH  = 16

typedef ap_int<16>   data_t;
typedef ap_uint<256> vec_t;      // 256-bit input vector  (16 × int16 = CH_TILE channels)
typedef ap_uint<128> out_vec_t;  // 128-bit output vector ( 8 × int16 = FILTERS_PER_TILE)

// -----------------------------------------------------------------------
// Kernel declaration — must match the extern "C" signature in cnn_accel.cpp
// -----------------------------------------------------------------------
extern "C" void cnn_accel(vec_t *image, vec_t *weights_flat, out_vec_t *output,
                          int total_filters, int img_height, int img_width,
                          int in_channels);

// -----------------------------------------------------------------------
// Helper: extract a signed int16 from an ap_uint<128> at filter index f (0-7)
// -----------------------------------------------------------------------
static data_t extract_filter(out_vec_t packed, int f) {
    return packed.range(f * 16 + 15, f * 16);
}

// -----------------------------------------------------------------------
// compute_expected_conv
//
// For "all-weights-are-1" and the pixel pattern below, computes the exact
// expected conv+ReLU output at padded output position (out_r, out_c).
//
// Input pattern (set during initialization):
//   pixel_val = (inner_r + inner_c + ch) % 5
// where inner_r/inner_c are 0-indexed inside the padded border.
//
// The kernel's output pixel (out_r, out_c) corresponds to the top-left
// corner of the 3×3 window at padded position (out_r, out_c) in the
// padded image (0-indexed), because conv_engine writes output only when
// r>=2 && c>=2, and the window top-left is at (r-2, c-2).
//
// So the 3×3 source window has its top-left at padded position (out_r, out_c).
// -----------------------------------------------------------------------
static int compute_expected_conv(int out_r, int out_c) {
    // Sum over the 3x3 kernel window
    int total = 0;
    for (int wr = 0; wr < K; wr++) {
        for (int wc = 0; wc < K; wc++) {
            int pad_r = out_r + wr;  // position in the padded image
            int pad_c = out_c + wc;

            // Is this position inside the inner (non-padded) region?
            bool inner_r = (pad_r >= PADDING) && (pad_r < PADDING + TEST_HEIGHT);
            bool inner_c = (pad_c >= PADDING) && (pad_c < PADDING + TEST_WIDTH);

            if (inner_r && inner_c) {
                // inner_r/inner_c are 0-indexed inside the padded border
                int ir = pad_r - PADDING;
                int ic = pad_c - PADDING;
                // Sum over all CH_TILE channels (weights are all 1)
                for (int ch = 0; ch < TEST_IN_CH; ch++) {
                    total += (ir + ic + ch) % 5;
                }
            }
            // else: padding pixel = 0, contributes nothing
        }
    }
    // ReLU: result is non-negative for all-positive weights and positive input
    // int16 truncation: values here are small enough not to overflow for this test
    return total;
}

// =============================================================================
int main() {
    // -----------------------------------------------------------------------
    // Allocate buffers
    // -----------------------------------------------------------------------
    int img_vec_count     = HW_PAD_H * HW_PAD_W * (TEST_IN_CH / CH_TILE);
    int weights_vec_count = TEST_FILTERS * (TEST_IN_CH / CH_TILE) * K * K;
    // Full-resolution output: (filters/8) tiles × out_h × out_w pixels
    int output_count      = (TEST_FILTERS / FILTERS_PER_TILE) * OUT_H * OUT_W;

    vec_t*     image       = new vec_t    [img_vec_count];
    vec_t*     weights_flat = new vec_t   [weights_vec_count];
    out_vec_t* output      = new out_vec_t[output_count];

    // -----------------------------------------------------------------------
    // Initialize image
    //   Zero the full padded buffer (border pixels = 0).
    //   Fill the inner TEST_HEIGHT × TEST_WIDTH region with:
    //     pixel_val = (inner_r + inner_c + ch) % 5   for each channel
    // -----------------------------------------------------------------------
    std::cout << "[TB] Initializing " << HW_PAD_H << "×" << HW_PAD_W
              << " padded image..." << std::endl;

    for (int i = 0; i < img_vec_count; i++) image[i] = 0;

    for (int r = 1; r <= TEST_HEIGHT; r++) {          // padded row 1..16
        for (int c = 1; c <= TEST_WIDTH; c++) {       // padded col 1..16
            int inner_r = r - PADDING;                // 0-indexed inner row
            int inner_c = c - PADDING;                // 0-indexed inner col

            // There is 1 ch_tile (TEST_IN_CH=16=CH_TILE), so one vec_t per pixel
            int ch_tiles = TEST_IN_CH / CH_TILE;
            for (int ch_t = 0; ch_t < ch_tiles; ch_t++) {
                vec_t val = 0;
                for (int ch_off = 0; ch_off < CH_TILE; ch_off++) {
                    int ch = ch_t * CH_TILE + ch_off;
                    data_t pixel_val = (inner_r + inner_c + ch) % 5;
                    val.range(ch_off * 16 + 15, ch_off * 16) = pixel_val;
                }
                image[(r * HW_PAD_W + c) * ch_tiles + ch_t] = val;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Initialize weights — all 1s.
    // With all-1 weights the conv output = sum of 3×3 window × all channels,
    // which is easy to compute analytically for the golden check below.
    // -----------------------------------------------------------------------
    std::cout << "[TB] Setting all weights to 1..." << std::endl;
    for (int i = 0; i < weights_vec_count; i++) {
        vec_t val = 0;
        for (int ch = 0; ch < CH_TILE; ch++) {
            val.range(ch * 16 + 15, ch * 16) = 1;
        }
        weights_flat[i] = val;
    }

    // -----------------------------------------------------------------------
    // Zero output buffer (good practice; kernel will overwrite valid pixels)
    // -----------------------------------------------------------------------
    for (int i = 0; i < output_count; i++) output[i] = 0;

    // -----------------------------------------------------------------------
    // Run kernel
    // -----------------------------------------------------------------------
    std::cout << "[TB] Running cnn_accel (filters=" << TEST_FILTERS
              << ", in_ch=" << TEST_IN_CH
              << ", img=" << HW_PAD_H << "×" << HW_PAD_W << ")..." << std::endl;

    cnn_accel(image, weights_flat, output,
              TEST_FILTERS, HW_PAD_H, HW_PAD_W, TEST_IN_CH);

    std::cout << "[TB] Kernel complete." << std::endl;

    // -----------------------------------------------------------------------
    // Golden check — one interior pixel (guaranteed full 3×3 window)
    //
    // We check output pixel (out_r=4, out_c=4) of tile 0.
    // "Interior" means all 9 window positions are inside the inner region,
    // so there are no border zeros to account for.
    // -----------------------------------------------------------------------
    int check_out_r = 4;
    int check_out_c = 4;
    int expected = compute_expected_conv(check_out_r, check_out_c);

    // Tile 0, pixel at (check_out_r, check_out_c), filter 0
    int check_pix_idx = 0 * (OUT_H * OUT_W) + check_out_r * OUT_W + check_out_c;
    data_t hw_f0 = extract_filter(output[check_pix_idx], 0);

    std::cout << "\n[GOLDEN CHECK] Output pixel (" << check_out_r << "," << check_out_c
              << ") tile=0 filter=0:" << std::endl;
    std::cout << "  Expected (all-1 weights, sum of 3x3 window × " << TEST_IN_CH
              << " channels): " << expected << std::endl;
    std::cout << "  Hardware output:  " << hw_f0 << std::endl;

    bool pass = ((int)hw_f0 == expected);
    std::cout << "  Result: " << (pass ? "PASS ✓" : "FAIL ✗") << std::endl;

    // -----------------------------------------------------------------------
    // Also verify that ALL filters produce the same value for tile 0
    // (since all weights are 1 and all filters see the same input, every
    //  filter in a tile should produce identical output for this test).
    // -----------------------------------------------------------------------
    bool all_filters_match = true;
    for (int f = 1; f < FILTERS_PER_TILE; f++) {
        data_t hw_f = extract_filter(output[check_pix_idx], f);
        if ((int)hw_f != expected) {
            std::cout << "  FAIL: filter " << f << " = " << hw_f
                      << " (expected " << expected << ")" << std::endl;
            all_filters_match = false;
        }
    }
    if (all_filters_match) {
        std::cout << "  All " << FILTERS_PER_TILE
                  << " filters in tile 0 match. ✓" << std::endl;
    }

    // -----------------------------------------------------------------------
    // Print full output map — tile 0, filter 0
    // Helps visually confirm the spatial pattern is correct.
    // -----------------------------------------------------------------------
    std::cout << "\n[OUTPUT MAP] Tile 0, Filter 0 — full "
              << OUT_H << "×" << OUT_W << " output:" << std::endl;
    std::cout << "  (border pixels from the line-buffer warm-up phase should be 0)" << std::endl;

    int tile0_offset = 0 * (OUT_H * OUT_W);
    for (int r = 0; r < OUT_H; r++) {
        std::cout << "  row " << std::setw(2) << r << ": ";
        for (int c = 0; c < OUT_W; c++) {
            data_t val = extract_filter(output[tile0_offset + r * OUT_W + c], 0);
            std::cout << std::setw(6) << val;
        }
        std::cout << std::endl;
    }

    // -----------------------------------------------------------------------
    // Confirm tile 1 output is non-trivially different from zeros
    // (sanity check that the outer filter loop in cnn_accel actually ran)
    // -----------------------------------------------------------------------
    int tile1_offset = 1 * (OUT_H * OUT_W);
    data_t tile1_sample = extract_filter(output[tile1_offset + check_pix_idx], 0);
    bool tile1_ok = ((int)tile1_sample == expected);
    std::cout << "\n[TILE LOOP CHECK] Tile 1, pixel(" << check_out_r
              << "," << check_out_c << "), filter 0 = " << tile1_sample
              << "  " << (tile1_ok ? "(matches expected — tile loop ran correctly) ✓"
                                   : "FAIL — tile loop may not have executed correctly ✗")
              << std::endl;

    // -----------------------------------------------------------------------
    // Summary
    // -----------------------------------------------------------------------
    bool overall = pass && all_filters_match && tile1_ok;
    std::cout << "\n======================================" << std::endl;
    std::cout << "Overall: " << (overall ? "ALL CHECKS PASSED ✓" : "ONE OR MORE CHECKS FAILED ✗")
              << std::endl;
    std::cout << "======================================" << std::endl;

    delete[] image;
    delete[] weights_flat;
    delete[] output;
    return overall ? 0 : 1;
}