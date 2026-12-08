// SPDX-License-Identifier: Apache-2.0
// Standalone zero-dependency C11 TCP fabric RTT/bandwidth & NIC/MTU/Wi-Fi prober.
// Supports standalone echo/sink/src server mode and client sweep mode:
//   - Small-frame RTT sweep: 4 KiB, 10 KiB, 64 KiB x 30 warm iterations -> min/p50/p95/jitter_iqr
//   - Pipelined 16 MiB (4 x 4 MiB) bulk BW x 8 rounds -> uplink/downlink/bidir GB/s
//   - Full-duplex poll()-driven I/O on both client and server (zero deadlock even under
//     stock Linux 212992 B rmem_max/wmem_max socket buffers)
//   - OS egress NIC/MTU/Wi-Fi metadata via getsockname() + getifaddrs()
//
// Build:
//   cc -O2 -std=c11 -Wall -Wextra tcp_probe.c -lm -o fabrictune-tcp-probe

#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <math.h>
#include <net/if.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define ST_MAX_FRAME_BYTES (4u * 1024u * 1024u)
#define ST_KIND_ECHO   0u
#define ST_KIND_UPLINK 1u
#define ST_KIND_DOWN   2u
#define ST_KIND_BIDIR  3u
#define ST_KIND_CLOSE  9u
#define ST_IO_TIMEOUT_SEC 10
#define ST_IO_TIMEOUT_MS  (ST_IO_TIMEOUT_SEC * 1000)
#define ST_RESP_QUEUE_CAP 64

#ifdef MSG_NOSIGNAL
#define ST_SEND_FLAGS MSG_NOSIGNAL
#else
#define ST_SEND_FLAGS 0
#endif

typedef struct {
  uint32_t kind;
  uint32_t tx_bytes;
  uint32_t rx_bytes;
  uint32_t seq;
} ProbeHdr;

typedef struct {
  uint32_t kind;
  uint32_t rx_bytes;
  uint32_t seq;
} PendingResp;

static double now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int set_nonblocking(int fd, int enable) {
  int flags = fcntl(fd, F_GETFL, 0);
  if (flags < 0) return -1;
  if (enable) flags |= O_NONBLOCK;
  else flags &= ~O_NONBLOCK;
  return fcntl(fd, F_SETFL, flags);
}

static int write_all(int fd, const void* buf, size_t len) {
  const uint8_t* p = (const uint8_t*)buf;
  size_t off = 0;
  while (off < len) {
    ssize_t n = send(fd, p + off, len - off, ST_SEND_FLAGS);
    if (n < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (n == 0) return -1;
    off += (size_t)n;
  }
  return 0;
}

static int read_all(int fd, void* buf, size_t len) {
  uint8_t* p = (uint8_t*)buf;
  size_t off = 0;
  while (off < len) {
    ssize_t n = recv(fd, p + off, len - off, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (n == 0) return -1;
    off += (size_t)n;
  }
  return 0;
}

static void tune_socket(int fd, int sock_buf_bytes) {
  int one = 1;
  (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
  (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  struct timeval tv;
  tv.tv_sec = ST_IO_TIMEOUT_SEC;
  tv.tv_usec = 0;
  (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  if (sock_buf_bytes > 0) {
    int buf_sz = sock_buf_bytes;
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
  }
}

static int cmp_double(const void* a, const void* b) {
  double da = *(const double*)a;
  double db = *(const double*)b;
  return (da < db) ? -1 : (da > db ? 1 : 0);
}

static double percentile(double* arr, size_t n, double q) {
  if (n == 0) return 0.0;
  qsort(arr, n, sizeof(double), cmp_double);
  double idx = q * (double)(n - 1);
  size_t lo = (size_t)floor(idx);
  size_t hi = (size_t)ceil(idx);
  double frac = idx - (double)lo;
  return arr[lo] * (1.0 - frac) + arr[hi] * frac;
}

typedef struct {
  char iface[64];
  char media[32];
  int mtu;
  int is_wifi;
  double link_gbps;
} NicMeta;

static void inspect_local_nic(int fd, NicMeta* out) {
  memset(out, 0, sizeof(*out));
  snprintf(out->iface, sizeof(out->iface), "unknown");
  snprintf(out->media, sizeof(out->media), "unknown");
  out->mtu = 0;
  out->is_wifi = 0;
  out->link_gbps = 0.0;

  struct sockaddr_storage ss;
  socklen_t slen = sizeof(ss);
  if (getsockname(fd, (struct sockaddr*)&ss, &slen) != 0) return;

  struct ifaddrs* ifa = NULL;
  if (getifaddrs(&ifa) != 0 || !ifa) return;

  for (struct ifaddrs* cur = ifa; cur; cur = cur->ifa_next) {
    if (!cur->ifa_addr || cur->ifa_addr->sa_family != ss.ss_family) continue;
    int match = 0;
    if (ss.ss_family == AF_INET) {
      const struct sockaddr_in* a = (const struct sockaddr_in*)&ss;
      const struct sockaddr_in* b = (const struct sockaddr_in*)cur->ifa_addr;
      match = (a->sin_addr.s_addr == b->sin_addr.s_addr);
    } else if (ss.ss_family == AF_INET6) {
      const struct sockaddr_in6* a = (const struct sockaddr_in6*)&ss;
      const struct sockaddr_in6* b = (const struct sockaddr_in6*)cur->ifa_addr;
      match = (memcmp(&a->sin6_addr, &b->sin6_addr, sizeof(a->sin6_addr)) == 0);
    }
    if (match) {
      snprintf(out->iface, sizeof(out->iface), "%s", cur->ifa_name);
      if (strncmp(cur->ifa_name, "lo", 2) == 0) {
        snprintf(out->media, sizeof(out->media), "loopback");
      }
      struct ifreq ifr;
      memset(&ifr, 0, sizeof(ifr));
      snprintf(ifr.ifr_name, sizeof(ifr.ifr_name), "%s", cur->ifa_name);
      if (ioctl(fd, SIOCGIFMTU, &ifr) == 0) {
        out->mtu = ifr.ifr_mtu;
      }
#ifdef __linux__
      char path[256];
      struct stat st;
      snprintf(path, sizeof(path), "/sys/class/net/%s/wireless", cur->ifa_name);
      if (stat(path, &st) == 0) {
        out->is_wifi = 1;
        snprintf(out->media, sizeof(out->media), "wifi");
      } else if (strcmp(out->media, "loopback") != 0) {
        snprintf(out->media, sizeof(out->media), "wired");
      }
      snprintf(path, sizeof(path), "/sys/class/net/%s/speed", cur->ifa_name);
      FILE* fp = fopen(path, "r");
      if (fp) {
        long mbps = 0;
        if (fscanf(fp, "%ld", &mbps) == 1 && mbps > 0) {
          out->link_gbps = (double)mbps / 1000.0;
        }
        fclose(fp);
      }
#else
      if (strcmp(out->media, "loopback") != 0) {
        if (strncmp(cur->ifa_name, "bridge", 6) == 0) {
          snprintf(out->media, sizeof(out->media), "thunderbolt");
        } else {
          snprintf(out->media, sizeof(out->media), "ethernet_or_wifi");
        }
      }
#endif
      break;
    }
  }
  freeifaddrs(ifa);
}

// Full-duplex poll()-driven server loop for one client connection.
// Concurrently drains incoming request headers/payloads (POLLIN) while streaming
// queued responses (POLLOUT), eliminating TCP buffer deadlocks during BIDIR sweeps.
static void serve_client_full_duplex(int cfd, uint8_t* rx_scratch, const uint8_t* tx_scratch) {
  if (set_nonblocking(cfd, 1) != 0) return;

  PendingResp q[ST_RESP_QUEUE_CAP];
  int q_head = 0, q_tail = 0, q_count = 0;

  // RX state: 0 = reading ProbeHdr, 1 = reading tx_b payload bytes
  int rx_state = 0;
  uint8_t rx_hdr_buf[sizeof(ProbeHdr)];
  size_t rx_hdr_off = 0;
  uint32_t cur_kind = 0, cur_tx_rem = 0, cur_rx_b = 0, cur_seq = 0;
  int cur_resp_queued = 0;
  int client_closed = 0;

  // TX state: 0 = idle, 1 = writing resp ProbeHdr, 2 = writing resp payload
  int tx_state = 0;
  uint8_t tx_hdr_buf[sizeof(ProbeHdr)];
  size_t tx_hdr_off = 0;
  size_t tx_pay_off = 0;
  uint32_t tx_pay_len = 0;

  for (;;) {
    // Pull next response from queue if TX is idle
    if (tx_state == 0 && q_count > 0) {
      PendingResp pr = q[q_head];
      q_head = (q_head + 1) % ST_RESP_QUEUE_CAP;
      q_count--;
      ProbeHdr resp;
      resp.kind = htonl(pr.kind);
      resp.tx_bytes = htonl(0);
      resp.rx_bytes = htonl(pr.rx_bytes);
      resp.seq = pr.seq;
      memcpy(tx_hdr_buf, &resp, sizeof(resp));
      tx_hdr_off = 0;
      tx_pay_off = 0;
      tx_pay_len = pr.rx_bytes;
      tx_state = 1;
    }

    if (client_closed && tx_state == 0 && q_count == 0) {
      break;
    }

    struct pollfd pfd;
    pfd.fd = cfd;
    pfd.events = 0;
    pfd.revents = 0;
    if (!client_closed && q_count < ST_RESP_QUEUE_CAP) {
      pfd.events |= POLLIN;
    }
    if (tx_state != 0) {
      pfd.events |= POLLOUT;
    }
    if (pfd.events == 0) break;

    int prc = poll(&pfd, 1, ST_IO_TIMEOUT_MS);
    if (prc < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (prc == 0) {
      // Timed out waiting for client progress
      break;
    }
    if (pfd.revents & (POLLERR | POLLNVAL)) break;

    // 1. Drain RX whenever readable
    if ((pfd.revents & (POLLIN | POLLHUP)) && !client_closed && q_count < ST_RESP_QUEUE_CAP) {
      for (;;) {
        if (rx_state == 0) {
          if (q_count >= ST_RESP_QUEUE_CAP) break;
          ssize_t n = recv(cfd, rx_hdr_buf + rx_hdr_off, sizeof(ProbeHdr) - rx_hdr_off, 0);
          if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            client_closed = 1;
            break;
          }
          if (n == 0) {
            client_closed = 1;
            break;
          }
          rx_hdr_off += (size_t)n;
          if (rx_hdr_off < sizeof(ProbeHdr)) continue;

          ProbeHdr hdr;
          memcpy(&hdr, rx_hdr_buf, sizeof(hdr));
          rx_hdr_off = 0;
          cur_kind = ntohl(hdr.kind);
          cur_tx_rem = ntohl(hdr.tx_bytes);
          cur_rx_b = ntohl(hdr.rx_bytes);
          cur_seq = hdr.seq;
          cur_resp_queued = 0;

          if (cur_kind == ST_KIND_CLOSE || cur_tx_rem > ST_MAX_FRAME_BYTES || cur_rx_b > ST_MAX_FRAME_BYTES) {
            client_closed = 1;
            break;
          }

          // For BIDIR, enqueue response immediately upon header arrival so full-duplex
          // return streaming overlaps from byte 0 while we continue draining cur_tx_rem.
          if (cur_kind == ST_KIND_BIDIR || cur_tx_rem == 0) {
            q[q_tail].kind = cur_kind;
            q[q_tail].rx_bytes = cur_rx_b;
            q[q_tail].seq = cur_seq;
            q_tail = (q_tail + 1) % ST_RESP_QUEUE_CAP;
            q_count++;
            cur_resp_queued = 1;
          }
          if (cur_tx_rem > 0) {
            rx_state = 1;
          }
        } else {
          size_t chunk = cur_tx_rem;
          if (chunk > 262144u) chunk = 262144u;
          ssize_t n = recv(cfd, rx_scratch, chunk, 0);
          if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            client_closed = 1;
            break;
          }
          if (n == 0) {
            client_closed = 1;
            break;
          }
          cur_tx_rem -= (uint32_t)n;
          if (cur_tx_rem == 0) {
            if (!cur_resp_queued) {
              q[q_tail].kind = cur_kind;
              q[q_tail].rx_bytes = cur_rx_b;
              q[q_tail].seq = cur_seq;
              q_tail = (q_tail + 1) % ST_RESP_QUEUE_CAP;
              q_count++;
              cur_resp_queued = 1;
            }
            rx_state = 0;
          }
        }
      }
    }

    // Pull newly queued response immediately so TX can make progress this iteration
    if (tx_state == 0 && q_count > 0) {
      PendingResp pr = q[q_head];
      q_head = (q_head + 1) % ST_RESP_QUEUE_CAP;
      q_count--;
      ProbeHdr resp;
      resp.kind = htonl(pr.kind);
      resp.tx_bytes = htonl(0);
      resp.rx_bytes = htonl(pr.rx_bytes);
      resp.seq = pr.seq;
      memcpy(tx_hdr_buf, &resp, sizeof(resp));
      tx_hdr_off = 0;
      tx_pay_off = 0;
      tx_pay_len = pr.rx_bytes;
      tx_state = 1;
    }

    // 2. Pump TX whenever writable
    if ((pfd.revents & POLLOUT) && tx_state != 0) {
      for (;;) {
        if (tx_state == 1) {
          ssize_t n = send(cfd, tx_hdr_buf + tx_hdr_off, sizeof(ProbeHdr) - tx_hdr_off, ST_SEND_FLAGS);
          if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            return;
          }
          if (n == 0) return;
          tx_hdr_off += (size_t)n;
          if (tx_hdr_off == sizeof(ProbeHdr)) {
            tx_state = (tx_pay_len > 0) ? 2 : 0;
            if (tx_state == 0) {
              if (q_count > 0) {
                PendingResp pr = q[q_head];
                q_head = (q_head + 1) % ST_RESP_QUEUE_CAP;
                q_count--;
                ProbeHdr resp;
                resp.kind = htonl(pr.kind);
                resp.tx_bytes = htonl(0);
                resp.rx_bytes = htonl(pr.rx_bytes);
                resp.seq = pr.seq;
                memcpy(tx_hdr_buf, &resp, sizeof(resp));
                tx_hdr_off = 0;
                tx_pay_off = 0;
                tx_pay_len = pr.rx_bytes;
                tx_state = 1;
              } else {
                break;
              }
            }
          }
        } else if (tx_state == 2) {
          size_t rem = (size_t)tx_pay_len - tx_pay_off;
          ssize_t n = send(cfd, tx_scratch + tx_pay_off, rem, ST_SEND_FLAGS);
          if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            return;
          }
          if (n == 0) return;
          tx_pay_off += (size_t)n;
          if (tx_pay_off == (size_t)tx_pay_len) {
            tx_state = 0;
            if (q_count > 0) {
              PendingResp pr = q[q_head];
              q_head = (q_head + 1) % ST_RESP_QUEUE_CAP;
              q_count--;
              ProbeHdr resp;
              resp.kind = htonl(pr.kind);
              resp.tx_bytes = htonl(0);
              resp.rx_bytes = htonl(pr.rx_bytes);
              resp.seq = pr.seq;
              memcpy(tx_hdr_buf, &resp, sizeof(resp));
              tx_hdr_off = 0;
              tx_pay_off = 0;
              tx_pay_len = pr.rx_bytes;
              tx_state = 1;
            } else {
              break;
            }
          }
        } else {
          break;
        }
      }
    }
  }
}

static int run_server(const char* bind_ip, int port, int max_clients, int sock_buf_bytes) {
  int lfd = socket(AF_INET, SOCK_STREAM, 0);
  if (lfd < 0) return 1;
  int one = 1;
  (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

  struct sockaddr_in addr;
  memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons((uint16_t)port);
  if (inet_pton(AF_INET, bind_ip, &addr.sin_addr) != 1) {
    close(lfd);
    return 1;
  }
  if (bind(lfd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
    perror("bind");
    close(lfd);
    return 1;
  }
  if (listen(lfd, 4) != 0) {
    perror("listen");
    close(lfd);
    return 1;
  }

  socklen_t alen = sizeof(addr);
  if (getsockname(lfd, (struct sockaddr*)&addr, &alen) == 0) {
    printf("READY %d\n", (int)ntohs(addr.sin_port));
    fflush(stdout);
  }

  uint8_t* tx_scratch = (uint8_t*)malloc(ST_MAX_FRAME_BYTES);
  uint8_t* rx_scratch = (uint8_t*)malloc(262144u);
  if (!tx_scratch || !rx_scratch) {
    free(tx_scratch);
    free(rx_scratch);
    close(lfd);
    return 1;
  }
  memset(tx_scratch, 0xA5, ST_MAX_FRAME_BYTES);

  int served = 0;
  while (max_clients <= 0 || served < max_clients) {
    int cfd = accept(lfd, NULL, NULL);
    if (cfd < 0) {
      if (errno == EINTR) continue;
      break;
    }
    tune_socket(cfd, sock_buf_bytes);
    serve_client_full_duplex(cfd, rx_scratch, tx_scratch);
    close(cfd);
    served++;
  }
  free(tx_scratch);
  free(rx_scratch);
  close(lfd);
  return 0;
}

static int run_rtt_size(int fd, uint8_t* tx, uint8_t* rx, uint32_t sz, int warm, int iters,
                        double* out_min, double* out_p50, double* out_p95, double* out_iqr) {
  double* samples = (double*)malloc(sizeof(double) * (size_t)iters);
  if (!samples) return -1;
  for (int i = 0; i < warm + iters; ++i) {
    ProbeHdr req;
    req.kind = htonl(ST_KIND_ECHO);
    req.tx_bytes = htonl(sz);
    req.rx_bytes = htonl(sz);
    req.seq = htonl((uint32_t)i);
    ProbeHdr resp;
    double t0 = now_us();
    if (write_all(fd, &req, sizeof(req)) != 0 ||
        write_all(fd, tx, sz) != 0 ||
        read_all(fd, &resp, sizeof(resp)) != 0 ||
        read_all(fd, rx, sz) != 0) {
      free(samples);
      return -1;
    }
    double dt = now_us() - t0;
    if (i >= warm) samples[i - warm] = dt;
  }
  *out_min = percentile(samples, (size_t)iters, 0.0);
  *out_p50 = percentile(samples, (size_t)iters, 0.50);
  *out_p95 = percentile(samples, (size_t)iters, 0.95);
  double q25 = percentile(samples, (size_t)iters, 0.25);
  double q75 = percentile(samples, (size_t)iters, 0.75);
  *out_iqr = (q75 > q25) ? (q75 - q25) : 0.0;
  free(samples);
  return 0;
}

// Full-duplex poll()-driven pipelined bulk round (4 x 4 MiB).
// Simultaneously sends outgoing request frames (POLLOUT) and drains incoming responses (POLLIN),
// preventing TCP buffer deadlock even under small stock Linux socket buffers (212992 B).
static int run_bulk_round_full_duplex(
    int fd,
    const uint8_t* tx,
    uint8_t* rx,
    uint32_t kind,
    int round_idx,
    int pipeline_frames,
    uint32_t frame_bytes,
    double* out_total_bytes) {
  if (set_nonblocking(fd, 1) != 0) return -1;

  const uint32_t tx_b = (kind == ST_KIND_UPLINK || kind == ST_KIND_BIDIR) ? frame_bytes : 0u;
  const uint32_t rx_b = (kind == ST_KIND_DOWN || kind == ST_KIND_BIDIR) ? frame_bytes : 0u;

  int tx_frame = 0;
  int tx_phase = 0;  // 0 = header, 1 = payload
  uint8_t tx_hdr_buf[sizeof(ProbeHdr)];
  size_t tx_off = 0;

  int rx_frame = 0;
  int rx_phase = 0;  // 0 = header, 1 = payload
  uint8_t rx_hdr_buf[sizeof(ProbeHdr)];
  size_t rx_off = 0;
  uint32_t rx_expected_pay = 0;

  double total_bytes = (double)pipeline_frames * (double)(tx_b + rx_b);
  int status = 0;

  // Prepare first outgoing header
  if (pipeline_frames > 0) {
    ProbeHdr req;
    req.kind = htonl(kind);
    req.tx_bytes = htonl(tx_b);
    req.rx_bytes = htonl(rx_b);
    req.seq = htonl((uint32_t)(round_idx * pipeline_frames));
    memcpy(tx_hdr_buf, &req, sizeof(req));
  }

  while (tx_frame < pipeline_frames || rx_frame < pipeline_frames) {
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = 0;
    pfd.revents = 0;
    if (tx_frame < pipeline_frames) pfd.events |= POLLOUT;
    if (rx_frame < pipeline_frames) pfd.events |= POLLIN;

    int prc = poll(&pfd, 1, ST_IO_TIMEOUT_MS);
    if (prc < 0) {
      if (errno == EINTR) continue;
      status = -1;
      break;
    }
    if (prc == 0) {
      status = -1;  // Timeout
      break;
    }
    if (pfd.revents & (POLLERR | POLLNVAL)) {
      status = -1;
      break;
    }

    if ((pfd.revents & POLLOUT) && tx_frame < pipeline_frames) {
      while (tx_frame < pipeline_frames) {
        if (tx_phase == 0) {
          ssize_t n = send(fd, tx_hdr_buf + tx_off, sizeof(ProbeHdr) - tx_off, ST_SEND_FLAGS);
          if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            status = -1;
            break;
          }
          if (n == 0) { status = -1; break; }
          tx_off += (size_t)n;
          if (tx_off == sizeof(ProbeHdr)) {
            tx_off = 0;
            if (tx_b > 0) {
              tx_phase = 1;
            } else {
              tx_frame++;
              if (tx_frame < pipeline_frames) {
                ProbeHdr req;
                req.kind = htonl(kind);
                req.tx_bytes = htonl(tx_b);
                req.rx_bytes = htonl(rx_b);
                req.seq = htonl((uint32_t)(round_idx * pipeline_frames + tx_frame));
                memcpy(tx_hdr_buf, &req, sizeof(req));
              }
            }
          }
        } else {
          ssize_t n = send(fd, tx + tx_off, (size_t)tx_b - tx_off, ST_SEND_FLAGS);
          if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            status = -1;
            break;
          }
          if (n == 0) { status = -1; break; }
          tx_off += (size_t)n;
          if (tx_off == (size_t)tx_b) {
            tx_off = 0;
            tx_phase = 0;
            tx_frame++;
            if (tx_frame < pipeline_frames) {
              ProbeHdr req;
              req.kind = htonl(kind);
              req.tx_bytes = htonl(tx_b);
              req.rx_bytes = htonl(rx_b);
              req.seq = htonl((uint32_t)(round_idx * pipeline_frames + tx_frame));
              memcpy(tx_hdr_buf, &req, sizeof(req));
            }
          }
        }
      }
      if (status != 0) break;
    }

    if ((pfd.revents & (POLLIN | POLLHUP)) && rx_frame < pipeline_frames) {
      while (rx_frame < pipeline_frames) {
        if (rx_phase == 0) {
          ssize_t n = recv(fd, rx_hdr_buf + rx_off, sizeof(ProbeHdr) - rx_off, 0);
          if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            status = -1;
            break;
          }
          if (n == 0) { status = -1; break; }
          rx_off += (size_t)n;
          if (rx_off == sizeof(ProbeHdr)) {
            ProbeHdr resp;
            memcpy(&resp, rx_hdr_buf, sizeof(resp));
            rx_off = 0;
            rx_expected_pay = ntohl(resp.rx_bytes);
            if (rx_expected_pay > ST_MAX_FRAME_BYTES) {
              status = -1;
              break;
            }
            if (rx_expected_pay > 0) {
              rx_phase = 1;
            } else {
              rx_frame++;
            }
          }
        } else {
          ssize_t n = recv(fd, rx + rx_off, (size_t)rx_expected_pay - rx_off, 0);
          if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            status = -1;
            break;
          }
          if (n == 0) { status = -1; break; }
          rx_off += (size_t)n;
          if (rx_off == (size_t)rx_expected_pay) {
            rx_off = 0;
            rx_phase = 0;
            rx_frame++;
          }
        }
      }
      if (status != 0) break;
    }
  }

  (void)set_nonblocking(fd, 0);
  *out_total_bytes = total_bytes;
  return status;
}

static int run_bulk_bw(int fd, uint8_t* tx, uint8_t* rx, uint32_t kind, int rounds, double* out_gb_s) {
  const uint32_t frame_bytes = ST_MAX_FRAME_BYTES;
  const int pipeline_frames = 4;  // 4 x 4 MiB = 16 MiB burst
  double* gbps = (double*)malloc(sizeof(double) * (size_t)rounds);
  if (!gbps) return -1;

  for (int r = 0; r < rounds + 1; ++r) {
    double t0 = now_us();
    double total_bytes = 0.0;
    if (run_bulk_round_full_duplex(fd, tx, rx, kind, r, pipeline_frames, frame_bytes, &total_bytes) != 0) {
      free(gbps);
      return -1;
    }
    double dt_s = (now_us() - t0) * 1e-6;
    if (r > 0 && dt_s > 0.0) {
      gbps[r - 1] = (total_bytes / dt_s) / 1e9;
    }
  }
  *out_gb_s = percentile(gbps, (size_t)rounds, 0.50);
  free(gbps);
  return 0;
}

static int run_client(const char* host, int port, int rtt_iters, int bulk_rounds, int sock_buf_bytes) {
  struct addrinfo hints, *res = NULL;
  memset(&hints, 0, sizeof(hints));
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  char port_s[16];
  snprintf(port_s, sizeof(port_s), "%d", port);
  if (getaddrinfo(host, port_s, &hints, &res) != 0 || !res) {
    fprintf(stderr, "ERROR: failed to resolve %s:%d\n", host, port);
    return 1;
  }

  int fd = -1;
  for (struct addrinfo* p = res; p; p = p->ai_next) {
    fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
    if (fd < 0) continue;
    tune_socket(fd, sock_buf_bytes);
    if (connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
    close(fd);
    fd = -1;
  }
  freeaddrinfo(res);
  if (fd < 0) {
    fprintf(stderr, "ERROR: connect failed to %s:%d\n", host, port);
    return 1;
  }
  tune_socket(fd, sock_buf_bytes);

  NicMeta nic;
  inspect_local_nic(fd, &nic);

  uint8_t* tx = (uint8_t*)malloc(ST_MAX_FRAME_BYTES);
  uint8_t* rx = (uint8_t*)malloc(ST_MAX_FRAME_BYTES);
  if (!tx || !rx) {
    free(tx); free(rx); close(fd);
    return 1;
  }
  memset(tx, 0x5Au, ST_MAX_FRAME_BYTES);

  double r4_min, r4_p50, r4_p95, r4_iqr;
  double r10_min, r10_p50, r10_p95, r10_iqr;
  double r64_min, r64_p50, r64_p95, r64_iqr;
  double bw_up = 0.0, bw_down = 0.0, bw_bidir = 0.0;

  int rc = 0;
  if (run_rtt_size(fd, tx, rx, 4096u, 5, rtt_iters, &r4_min, &r4_p50, &r4_p95, &r4_iqr) != 0 ||
      run_rtt_size(fd, tx, rx, 10240u, 5, rtt_iters, &r10_min, &r10_p50, &r10_p95, &r10_iqr) != 0 ||
      run_rtt_size(fd, tx, rx, 65536u, 5, rtt_iters, &r64_min, &r64_p50, &r64_p95, &r64_iqr) != 0 ||
      run_bulk_bw(fd, tx, rx, ST_KIND_UPLINK, bulk_rounds, &bw_up) != 0 ||
      run_bulk_bw(fd, tx, rx, ST_KIND_DOWN, bulk_rounds, &bw_down) != 0 ||
      run_bulk_bw(fd, tx, rx, ST_KIND_BIDIR, bulk_rounds, &bw_bidir) != 0) {
    rc = 1;
  }

  ProbeHdr bye = {htonl(ST_KIND_CLOSE), 0, 0, 0};
  (void)write_all(fd, &bye, sizeof(bye));
  free(tx);
  free(rx);
  close(fd);

  if (rc != 0) {
    fprintf(stderr, "ERROR: TCP probe failed during transfer\n");
    return 1;
  }

  printf("{\n");
  printf("  \"ok\": true,\n");
  printf("  \"probe_backend\": \"native_c\",\n");
  printf("  \"rtt_min_us\": %.2f,\n", r4_min);
  printf("  \"rtt_p50_us\": %.2f,\n", r4_p50);
  printf("  \"rtt_p95_us\": %.2f,\n", r4_p95);
  printf("  \"jitter_iqr_us\": %.2f,\n", r4_iqr);
  printf("  \"rtt_by_size\": {\n");
  printf("    \"4096\": {\"min_us\": %.2f, \"p50_us\": %.2f, \"p95_us\": %.2f, \"jitter_iqr_us\": %.2f},\n",
         r4_min, r4_p50, r4_p95, r4_iqr);
  printf("    \"10240\": {\"min_us\": %.2f, \"p50_us\": %.2f, \"p95_us\": %.2f, \"jitter_iqr_us\": %.2f},\n",
         r10_min, r10_p50, r10_p95, r10_iqr);
  printf("    \"65536\": {\"min_us\": %.2f, \"p50_us\": %.2f, \"p95_us\": %.2f, \"jitter_iqr_us\": %.2f}\n",
         r64_min, r64_p50, r64_p95, r64_iqr);
  printf("  },\n");
  printf("  \"bw_uplink_GB_s\": %.4f,\n", bw_up);
  printf("  \"bw_downlink_GB_s\": %.4f,\n", bw_down);
  printf("  \"bw_bidir_GB_s\": %.4f,\n", bw_bidir);
  printf("  \"nic\": {\n");
  printf("    \"iface\": \"%s\",\n", nic.iface);
  printf("    \"media\": \"%s\",\n", nic.media);
  printf("    \"mtu\": %d,\n", nic.mtu);
  printf("    \"is_wifi\": %s,\n", nic.is_wifi ? "true" : "false");
  printf("    \"link_gbps\": %.3f\n", nic.link_gbps);
  printf("  }\n");
  printf("}\n");
  return 0;
}

int main(int argc, char** argv) {
  (void)signal(SIGPIPE, SIG_IGN);
  const char* mode = "client";
  const char* host = "127.0.0.1";
  const char* bind_ip = "127.0.0.1";
  int port = 0;
  int rtt_iters = 30;
  int bulk_rounds = 8;
  int max_clients = 1;
  int sock_buf_bytes = 4 * 1024 * 1024;

  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
    else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
    else if (strcmp(argv[i], "--bind") == 0 && i + 1 < argc) bind_ip = argv[++i];
    else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
    else if (strcmp(argv[i], "--rtt-iters") == 0 && i + 1 < argc) rtt_iters = atoi(argv[++i]);
    else if (strcmp(argv[i], "--bulk-rounds") == 0 && i + 1 < argc) bulk_rounds = atoi(argv[++i]);
    else if (strcmp(argv[i], "--max-clients") == 0 && i + 1 < argc) max_clients = atoi(argv[++i]);
    else if (strcmp(argv[i], "--sock-buf") == 0 && i + 1 < argc) sock_buf_bytes = atoi(argv[++i]);
  }
  if (rtt_iters < 5) rtt_iters = 5;
  if (bulk_rounds < 2) bulk_rounds = 2;

  if (strcmp(mode, "server") == 0) {
    return run_server(bind_ip, port, max_clients, sock_buf_bytes);
  }
  if (port <= 0) {
    fprintf(stderr, "ERROR: --port <port> required in client mode\n");
    return 2;
  }
  return run_client(host, port, rtt_iters, bulk_rounds, sock_buf_bytes);
}
