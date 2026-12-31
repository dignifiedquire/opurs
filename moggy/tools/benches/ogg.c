/* The loops in C of the benchmark. Each returns the length of its result, and copies the result to
   `out` if that is not NULL. */

#include <string.h>
#include <ogg/ogg.h>

/* Reads the packets of a file with the serial number 0. */
long bench_read(const unsigned char *file, long len, long block, unsigned char *out){
  ogg_sync_state oy;
  ogg_stream_state os;
  ogg_page og;
  ogg_packet op;
  long total = 0;

  ogg_sync_init(&oy);
  ogg_stream_init(&os, 0);
  while(len > 0){
    long bytes = len < block ? len : block;
    memcpy(ogg_sync_buffer(&oy, bytes), file, bytes);
    ogg_sync_wrote(&oy, bytes);
    file += bytes;
    len -= bytes;
    while(ogg_sync_pageout(&oy, &og) == 1){
      ogg_stream_pagein(&os, &og);
      while(ogg_stream_packetout(&os, &op) == 1){
        if(out) memcpy(out + total, op.packet, op.bytes);
        total += op.bytes;
      }
    }
  }
  ogg_stream_clear(&os);
  ogg_sync_clear(&oy);
  return total;
}

static long put_page(const ogg_page *og, unsigned char *out, long total){
  if(out){
    memcpy(out + total, og->header, og->header_len);
    memcpy(out + total + og->header_len, og->body, og->body_len);
  }
  return total + og->header_len + og->body_len;
}

/* Writes the pages of packets with the same length. */
long bench_write(const unsigned char *data, long len, long packet_len, unsigned char *out){
  ogg_stream_state os;
  ogg_page og;
  ogg_packet op;
  long i, total = 0;

  ogg_stream_init(&os, 0);
  memset(&op, 0, sizeof(op));
  op.bytes = packet_len;
  for(i = 0; i < len; i += packet_len){
    op.packet = (unsigned char *)data + i;
    op.granulepos = i;
    ogg_stream_packetin(&os, &op);
    while(ogg_stream_pageout(&os, &og)) total = put_page(&og, out, total);
  }
  while(ogg_stream_flush(&os, &og)) total = put_page(&og, out, total);
  ogg_stream_clear(&os);
  return total;
}

/* The loops for one bit order. Each does the same work `rounds` times. */
#define BIT_LOOPS(prefix) \
static long prefix##_pack(const ogg_uint32_t *words, const int *bits, long count, long rounds, \
                          unsigned char *out){ \
  oggpack_buffer b; \
  long i, total = 0; \
  prefix##_writeinit(&b); \
  while(rounds-- > 0){ \
    prefix##_reset(&b); \
    for(i = 0; i < count; i++) prefix##_write(&b, words[i], bits[i]); \
    total = prefix##_bytes(&b); \
  } \
  if(out) memcpy(out, prefix##_get_buffer(&b), total); \
  prefix##_writeclear(&b); \
  return total; \
} \
static long prefix##_copy(const unsigned char *source, long len, int offset, long rounds, \
                          unsigned char *out){ \
  oggpack_buffer b; \
  long total = 0; \
  prefix##_writeinit(&b); \
  while(rounds-- > 0){ \
    prefix##_reset(&b); \
    prefix##_write(&b, 0, offset); \
    prefix##_writecopy(&b, (void *)source, len * 8); \
    total = prefix##_bytes(&b); \
  } \
  if(out) memcpy(out, prefix##_get_buffer(&b), total); \
  prefix##_writeclear(&b); \
  return total; \
} \
static ogg_uint32_t prefix##_unpack(const unsigned char *packed, long len, const int *bits, \
                                    long count, long rounds, ogg_uint32_t *out){ \
  oggpack_buffer b; \
  long i; \
  ogg_uint32_t sum = 0; \
  while(rounds-- > 0){ \
    prefix##_readinit(&b, (unsigned char *)packed, len); \
    for(i = 0; i < count; i++){ \
      ogg_uint32_t word = prefix##_read(&b, bits[i]); \
      if(out) out[i] = word; \
      sum += word; \
    } \
  } \
  return sum; \
}

BIT_LOOPS(oggpack)
BIT_LOOPS(oggpackB)

/* Packs `count` words. */
long bench_pack(int msb, const ogg_uint32_t *words, const int *bits, long count, long rounds,
                unsigned char *out){
  return (msb ? oggpackB_pack : oggpack_pack)(words, bits, count, rounds, out);
}

/* Copies `len` bytes behind `offset` bits. */
long bench_copy(int msb, const unsigned char *source, long len, int offset, long rounds,
                unsigned char *out){
  return (msb ? oggpackB_copy : oggpack_copy)(source, len, offset, rounds, out);
}

/* Reads `count` words and returns their sum. */
ogg_uint32_t bench_unpack(int msb, const unsigned char *packed, long len, const int *bits,
                          long count, long rounds, ogg_uint32_t *out){
  return (msb ? oggpackB_unpack : oggpack_unpack)(packed, len, bits, count, rounds, out);
}
