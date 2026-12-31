/* harness_proto.h: serial harness wire format, protocol version 6.
 *
 * Little-endian, packed.  This header is the single source of truth for the
 * protocol (harness_protocol.md, Appendix A); the host codec and the .proto
 * file mirror it.  Decode received packets by memcpy into these structs, never
 * by casting a pointer into a receive buffer. */
#ifndef HARNESS_PROTO_H
#define HARNESS_PROTO_H

#include <stdint.h>

#define PROTO_MAGIC        0x4B54u   /* bytes 0x54 0x4B, "TK" */
#define PROTO_MAGIC_B0     0x54u
#define PROTO_MAGIC_B1     0x4Bu
#define PROTO_VERSION      6u   /* 2: planar (CHW) tensor; 3: REGION_NMS times
                                   the deployed post-processing stage; 4:
                                   COMP/OFFLOAD regions, discriminator and
                                   offload CONFIG, offload trailer; 5:
                                   FRAME_HDR; 6: the laptop's detections in
                                   RESULT, longer offload trailer */
#define SEQ_UNSOLICITED    0xFFFFu
#define MAX_CTRL_PAYLOAD   64u
#define MAX_LOG_TEXT       240u
#define FMT_INT8_RGB_PLANAR 1u  /* int8, R, G, B planes */
#define PROF_N_REGIONS     7u
#define FRAME_SIDE         640u     /* FRAME_HDR's image: 640x640 RGB888 */
#define FRAME_LEN          (FRAME_SIDE * FRAME_SIDE * 3u)

enum { MSG_HELLO_REQ = 0x01, MSG_CONFIG = 0x02, MSG_IMAGE_HDR = 0x03,
       MSG_FRAME_HDR = 0x04,    /* offload build only */
       MSG_HELLO = 0x81, MSG_ACK = 0x82, MSG_READY = 0x83, MSG_RESULT = 0x84,
       MSG_LOG = 0x8E, MSG_ERROR = 0x8F };

enum { ERR_HDR_CRC = 0x01, ERR_BAD_VERSION, ERR_BAD_TYPE, ERR_BAD_STATE, ERR_BAD_LEN,
       ERR_PAYLOAD_CRC, ERR_BAD_SHAPE, ERR_BAD_FORMAT, ERR_RX_TIMEOUT, ERR_TENSOR_CRC,
       ERR_BAD_CONFIG, ERR_NPU_FAIL, ERR_INTERNAL };

enum { ST_IDLE = 0, ST_RX_TENSOR = 1, ST_RUN = 2 };

#define HDR_FLAG_BOOT        (1u << 0)
#define CFG_FLAG_PROFILE     (1u << 0)
#define CFG_FLAG_FEATURES    (1u << 1)
#define CFG_FLAG_DISC        (1u << 2)
#define CFG_FLAG_OFFLOAD_FORCE (1u << 3)  /* offload every image, whatever z is */
#define RES_STATUS_TRUNC     (1u << 0)
#define RES_STATUS_DEPLOY_DIFFERS (1u << 1)  /* deployed list isn't the eval list's start */
#define RES_FLAG_DISC_VALID  (1u << 0)
#define RES_FLAG_DISC_Z      (1u << 1)  /* the discriminator's decision z = 1 */
#define RES_FLAG_OFFLOAD     (1u << 2)  /* the laptop's det_t[n_edge], then an
                                           offload_t, follow the features */
#define RES_FLAG_EDGE_FINAL  (1u << 3)  /* the laptop's list is the final result
                                           (it may be empty); clear: the N6's */
#define BUILD_FLAG_PROFILING (1u << 0)
#define BUILD_FLAG_DISC      (1u << 1)
#define BUILD_FLAG_HARNESS   (1u << 2)
#define BUILD_FLAG_IRQ_COUNTED (1u << 3)  /* timing_t.irq_npu is counted */
#define BUILD_FLAG_OFFLOAD   (1u << 4)  /* offload variant: RESULT has offload_t */

/* config_t.off_mode: how the frame is compressed before it is sent. */
#define OFF_MODE_NONE        0u
#define OFF_MODE_JPEG        1u         /* reserved: refused until implemented */
#define OFF_MODE_H264        2u         /* reserved: refused until implemented */

/* offload_t.status bits; 0 with attempts > 0 = the frame was sent, the peer
 * confirmed it and returned its detections.  With only the last two bits the
 * frame still arrived. */
#define OFF_STATUS_NOT_IMPL  (1u << 0)  /* this build has no offload path yet */
#define OFF_STATUS_NO_FRAME  (1u << 1)  /* the image came by IMAGE_HDR: no frame */
#define OFF_STATUS_NO_LINK   (1u << 2)  /* Ethernet link down */
#define OFF_STATUS_NO_PEER   (1u << 3)  /* the laptop's MAC is not known yet */
#define OFF_STATUS_BAD_REPLY (1u << 4)  /* reply length or CRC wrong */
#define OFF_STATUS_TIMEOUT   (1u << 5)  /* no reply in time */
#define OFF_STATUS_NO_RESULT (1u << 6)  /* no detections in time, or refused */
#define OFF_STATUS_BAD_RESULT (1u << 7) /* malformed detections message */

#define OFF_MAX_EDGE_DET     100u       /* cap on offload_t.n_edge */

#define PACKED __attribute__((packed))

typedef struct PACKED {
    uint16_t magic;
    uint8_t  version;
    uint8_t  type;
    uint16_t seq;
    uint16_t flags;
    uint32_t payload_len;
    uint32_t payload_crc;
    uint32_t header_crc;
} pkt_hdr_t;

typedef struct PACKED {
    uint8_t  fw_git_sha[20];
    uint32_t model_crc;
    uint32_t build_flags;
    uint32_t cpu_hz;
    uint32_t npu_hz;
    uint16_t in_width;
    uint16_t in_height;
    uint8_t  in_channels;
    uint8_t  in_format;
    uint16_t max_det;
    float    in_scale;
    int32_t  in_zero_point;
    uint32_t prof_overhead;
    uint16_t sz_pkt_hdr;
    uint16_t sz_img_hdr;
    uint16_t sz_result_hdr;
    uint16_t sz_det;
    uint16_t n_features;
    uint16_t n_regions;
} hello_t;

typedef struct PACKED {
    float    score_floor_eval;
    float    score_floor_deploy;
    float    nms_iou;
    uint16_t max_det;
    uint16_t flags;
    uint32_t rx_timeout_ms;
    /* v4: discriminator, checked only when CFG_FLAG_DISC is set */
    float    disc_min;          /* x: r is drawn uniform in [x, y] */
    float    disc_max;          /* y */
    float    disc_thr;          /* t: z = (r >= t) */
    uint32_t disc_seed;         /* PRNG seed; 0 = hardware TRNG */
    /* v4: offload */
    uint8_t  off_mode;          /* OFF_MODE_* */
    uint8_t  reserved[3];       /* 0 */
} config_t;

typedef struct PACKED {
    uint8_t  acked_type;
    uint8_t  reserved;
    uint16_t status;
} ack_t;

typedef struct PACKED {
    uint32_t image_id;
    uint16_t width;
    uint16_t height;
    uint8_t  channels;
    uint8_t  format;
    uint16_t reserved;
    uint32_t tensor_len;
    uint32_t tensor_crc;
} img_hdr_t;

/* A FRAME_SIDE x FRAME_SIDE letterboxed RGB888 image (R, G, B per pixel, rows
 * top to bottom), sent instead of a tensor.  The board resizes the source
 * rectangle into the destination rectangle of the model input, sets the rest
 * to 114, quantises and runs the model; the frame itself is what the offload
 * sends.  Neither side of the rectangle may grow. */
typedef struct PACKED {
    uint32_t image_id;
    uint32_t frame_len;         /* FRAME_LEN */
    uint32_t frame_crc;         /* CRC-32 of the frame bytes */
    uint16_t src_x, src_y, src_w, src_h;    /* image area in the frame */
    uint16_t dst_x, dst_y, dst_w, dst_h;    /* image area in the model input */
} frame_hdr_t;

typedef struct PACKED {
    uint32_t image_id;
    uint32_t tensor_len;        /* bytes expected: the tensor or the frame */
} ready_t;

typedef struct PACKED {
    uint32_t cpu_hz;
    uint32_t npu_hz;
    uint32_t cyc[PROF_N_REGIONS];
    uint32_t tim_npu;
    uint32_t tim_hz;
    uint16_t irq_npu;
    uint16_t valid;
} timing_t;

typedef struct PACKED {
    uint32_t image_id;
    uint16_t status;
    uint16_t n_det;
    uint16_t n_features;
    uint16_t flags;
    float    disc_score;
    timing_t timing;
} result_hdr_t;

typedef struct PACKED {
    float    x1, y1, x2, y2;
    float    score;
    uint16_t cls;
    uint16_t reserved;
} det_t;

/* RESULT trailer, when flags has RES_FLAG_OFFLOAD.  The n_edge det_t of the
 * laptop, in pixels of the FRAME_SIDE frame, are between the features and it. */
typedef struct PACKED {
    uint8_t  z;                 /* the discriminator's decision */
    uint8_t  mode;              /* OFF_MODE_* used */
    uint16_t status;            /* OFF_STATUS_* bits */
    float    r;                 /* the discriminator's draw */
    uint32_t bytes_raw;         /* frame size before compression */
    uint32_t bytes_sent;        /* message size after compression */
    uint16_t chunks;            /* datagrams per send */
    uint16_t attempts;          /* sends of the message */
    uint32_t send_us;           /* first chunk queued to last chunk out */
    uint32_t wait_us;           /* last chunk out to reply complete */
    uint32_t result_us;         /* reply to the laptop's detections complete */
    uint32_t infer_us;          /* inference time the laptop reports */
    uint16_t n_edge;            /* the laptop's det_t; 0 unless
                                   RES_FLAG_EDGE_FINAL */
    uint16_t reserved;
} offload_t;

typedef struct PACKED {
    uint16_t code;
    uint8_t  state;
    uint8_t  reserved;
    uint32_t detail;
} error_t;

typedef struct PACKED {
    uint8_t  level;
    uint8_t  reserved[3];
    /* followed by up to MAX_LOG_TEXT bytes of UTF-8, not NUL-terminated */
} log_hdr_t;

_Static_assert(sizeof(pkt_hdr_t)    == 20, "pkt_hdr_t");
_Static_assert(sizeof(hello_t)      == 68, "hello_t");
_Static_assert(sizeof(config_t)     == 40, "config_t");
_Static_assert(sizeof(ack_t)        ==  4, "ack_t");
_Static_assert(sizeof(img_hdr_t)    == 20, "img_hdr_t");
_Static_assert(sizeof(frame_hdr_t)  == 28, "frame_hdr_t");
_Static_assert(sizeof(ready_t)      ==  8, "ready_t");
_Static_assert(sizeof(timing_t)     == 48, "timing_t");
_Static_assert(sizeof(result_hdr_t) == 64, "result_hdr_t");
_Static_assert(sizeof(det_t)        == 24, "det_t");
_Static_assert(sizeof(offload_t)    == 40, "offload_t");
_Static_assert(sizeof(error_t)      ==  8, "error_t");
_Static_assert(sizeof(log_hdr_t)    ==  4, "log_hdr_t");
_Static_assert(sizeof(config_t) <= MAX_CTRL_PAYLOAD, "CONFIG fits a control payload");

#endif /* HARNESS_PROTO_H */
