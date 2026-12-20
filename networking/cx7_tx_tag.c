// Persistent ConnectX-7 RDMA-TX EtherType tagger for hardware-hairpinned switchless RoCE rings.
// Installs an MLX5DV_FLOW_TABLE_TYPE_RDMA_TX rule per (dev, dst_ip) pair that rewrites
// outer EtherType 0x0800 -> 0x88b5 on outgoing RoCE v2 packets destined for opposite-rank IPs.
// Intermediate ConnectX-7 NICs bypass RDMA RX steering, match `tc flower protocol 0x88b5`,
// restore EtherType 0x0800 + rewrite L2 MACs, and hairpin out the sibling port in ASIC hardware.
//
// Build: gcc -O2 -Wall cx7_tx_tag.c -o cx7_tx_tag -libverbs -lmlx5
// Usage: sudo cx7_tx_tag <ib_dev:dst_ip> [<ib_dev:dst_ip> ...]
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>
#include <poll.h>
#include <rdma/mlx5_user_ioctl_verbs.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int s) { (void)s; g_stop = 1; }

struct Rule {
  struct ibv_context* ctx;
  struct mlx5dv_flow_matcher* matcher;
  struct ibv_flow_action* act;
  struct ibv_flow* flow;
};

static void set_be16(uint8_t* p, uint16_t v) {
  p[0] = (uint8_t)(v >> 8);
  p[1] = (uint8_t)(v & 0xff);
}
static void set_be32(uint8_t* p, uint32_t v) {
  p[0] = (uint8_t)(v >> 24);
  p[1] = (uint8_t)(v >> 16);
  p[2] = (uint8_t)(v >> 8);
  p[3] = (uint8_t)(v & 0xff);
}

static struct ibv_context* open_dev(const char* name) {
  int n = 0;
  errno = 0;
  struct ibv_device** list = ibv_get_device_list(&n);
  if (!list) {
    fprintf(stderr, "cx7_tx_tag: ibv_get_device_list failed: %s (errno=%d)\n",
            strerror(errno), errno);
    return NULL;
  }
  struct ibv_context* ctx = NULL;
  for (int i = 0; i < n; ++i) {
    if (!strcmp(ibv_get_device_name(list[i]), name)) {
      errno = 0;
      ctx = ibv_open_device(list[i]);
      break;
    }
  }
  ibv_free_device_list(list);
  if (!ctx) errno = ENODEV;
  return ctx;
}

static int install_rule(struct Rule* r, const char* dev, const char* ip_str) {
  memset(r, 0, sizeof(*r));
  struct in_addr ina;
  if (inet_pton(AF_INET, ip_str, &ina) != 1) {
    fprintf(stderr, "cx7_tx_tag: bad ip %s\n", ip_str);
    return -1;
  }
  uint32_t dip = ntohl(ina.s_addr);

  r->ctx = open_dev(dev);
  if (!r->ctx) {
    fprintf(stderr, "cx7_tx_tag: cannot open %s: %s (errno=%d)\n", dev, strerror(errno), errno);
    return -1;
  }
  errno = 0;
  int fl = fcntl(r->ctx->async_fd, F_GETFL);
  if (fl < 0 || fcntl(r->ctx->async_fd, F_SETFL, fl | O_NONBLOCK) < 0) {
    fprintf(stderr, "cx7_tx_tag: cannot set async_fd non-blocking for %s: %s\n",
            dev, strerror(errno));
    return -1;
  }

  // struct mlx5_ifc_fte_match_param_bits (512 B): outer_headers at byte 0
  //   6..7: ethertype, 16: ip_protocol, 18[4:1]: ip_version, 30..31: udp_dport, 60..63: dst_ipv4
  const size_t msz = 512;
  struct {
    size_t match_sz;
    uint64_t match_buf[64];
  } mask, val;
  memset(&mask, 0, sizeof(mask));
  memset(&val, 0, sizeof(val));
  mask.match_sz = msz;
  val.match_sz = msz;

  uint8_t* mb = (uint8_t*)mask.match_buf;
  uint8_t* vb = (uint8_t*)val.match_buf;

  set_be16(mb + 6, 0xffff);
  set_be16(vb + 6, 0x0800);  // IPv4
  mb[16] = 0xff;
  vb[16] = 17;               // UDP
  mb[18] = 0x1e;             // ip_version
  vb[18] = (4 << 1);         // IPv4
  set_be16(mb + 30, 0xffff);
  set_be16(vb + 30, 4791);   // RoCE v2 UDP dst port
  set_be32(mb + 60, 0xffffffffu);
  set_be32(vb + 60, dip);

  struct mlx5dv_flow_matcher_attr ma;
  memset(&ma, 0, sizeof(ma));
  ma.type = IBV_FLOW_ATTR_NORMAL;
  ma.priority = 0;
  ma.match_criteria_enable = 1;  // outer_headers
  ma.match_mask = (struct mlx5dv_flow_match_parameters*)&mask;
  ma.comp_mask = MLX5DV_FLOW_MATCHER_MASK_FT_TYPE;
  ma.ft_type = (enum mlx5dv_flow_table_type)MLX5_IB_UAPI_FLOW_TABLE_TYPE_RDMA_TX;

  errno = 0;
  r->matcher = mlx5dv_create_flow_matcher(r->ctx, &ma);
  if (!r->matcher) {
    fprintf(stderr, "cx7_tx_tag: %s create_flow_matcher(RDMA_TX) failed: %s (errno=%d)\n",
            dev, strerror(errno), errno);
    return -1;
  }

  // struct mlx5_ifc_set_action_in_bits: SET OUT_ETHERTYPE (0x3), len=16, val=0x88b5.
  // Build the 8-byte action in an aligned uint64_t so the (uint64_t*) API never sees an
  // unaligned pointer (C undefined behavior).
  uint64_t act_words[1] = {0};
  uint8_t* act_buf = (uint8_t*)act_words;
  set_be32(act_buf + 0, (0x1u << 28) | (0x3u << 16) | 16u);
  set_be32(act_buf + 4, 0x000088b5u);

  errno = 0;
  r->act = mlx5dv_create_flow_action_modify_header(
      r->ctx, sizeof(act_words), act_words,
      (enum mlx5dv_flow_table_type)MLX5_IB_UAPI_FLOW_TABLE_TYPE_RDMA_TX);
  if (!r->act) {
    fprintf(stderr, "cx7_tx_tag: %s create_flow_action_modify_header failed: %s (errno=%d)\n",
            dev, strerror(errno), errno);
    return -1;
  }

  struct mlx5dv_flow_action_attr aa[1];
  memset(aa, 0, sizeof(aa));
  aa[0].type = MLX5DV_FLOW_ACTION_IBV_FLOW_ACTION;
  aa[0].action = r->act;

  errno = 0;
  r->flow = mlx5dv_create_flow(r->matcher, (struct mlx5dv_flow_match_parameters*)&val, 1, aa);
  if (!r->flow) {
    fprintf(stderr, "cx7_tx_tag: %s create_flow(%s) failed: %s (errno=%d)\n",
            dev, ip_str, strerror(errno), errno);
    return -1;
  }
  printf("cx7_tx_tag: %s dst=%s -> ethertype 0x88b5 INSTALLED\n", dev, ip_str);
  fflush(stdout);
  return 0;
}

static void destroy_rules(struct Rule* rules, int nr) {
  for (int i = 0; i < nr; ++i) {
    if (rules[i].flow) ibv_destroy_flow(rules[i].flow);
    if (rules[i].act) ibv_destroy_flow_action(rules[i].act);
    if (rules[i].matcher) mlx5dv_destroy_flow_matcher(rules[i].matcher);
    if (rules[i].ctx) ibv_close_device(rules[i].ctx);
  }
}

static int fatal_event(enum ibv_event_type t) {
  // Only a device-fatal event invalidates our local mlx5dv TX steering rules. Link flaps and
  // neighbor reboots (PORT_ERR, LID/GID_CHANGE, CLIENT_REREGISTER) are logged but must not exit:
  // exiting tears down both domains' rules and causes restart storms across the ring.
  return t == IBV_EVENT_DEVICE_FATAL;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "Usage: %s <ib_dev:dst_ip> [...]\n", argv[0]);
    return 2;
  }
  signal(SIGINT, on_sig);
  signal(SIGTERM, on_sig);
  int nr = argc - 1;
  struct Rule* rules = calloc(nr, sizeof(struct Rule));
  if (!rules) {
    fprintf(stderr, "cx7_tx_tag: calloc failed\n");
    return 1;
  }
  for (int i = 0; i < nr; ++i) {
    char buf[128];
    strncpy(buf, argv[i + 1], sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = 0;
    char* colon = strchr(buf, ':');
    if (!colon) {
      fprintf(stderr, "bad arg: %s\n", argv[i + 1]);
      destroy_rules(rules, nr);
      free(rules);
      return 2;
    }
    *colon = 0;
    if (install_rule(&rules[i], buf, colon + 1) != 0) {
      destroy_rules(rules, nr);
      free(rules);
      return 1;
    }
  }
  int rc = 0;
  if (getenv("CX7_TX_TAG_ONESHOT")) {
    sleep(1);
  } else {
    struct pollfd* pfds = calloc(nr, sizeof(struct pollfd));
    if (!pfds) {
      fprintf(stderr, "cx7_tx_tag: calloc failed\n");
      destroy_rules(rules, nr);
      free(rules);
      return 1;
    }
    for (int i = 0; i < nr; ++i) {
      pfds[i].fd = rules[i].ctx->async_fd;
      pfds[i].events = POLLIN;
    }
    while (!g_stop) {
      int pr = poll(pfds, (nfds_t)nr, 1000);
      if (pr < 0) {
        if (errno == EINTR) continue;
        fprintf(stderr, "cx7_tx_tag: poll failed: %s\n", strerror(errno));
        rc = 1;
        break;
      }
      if (pr == 0) continue;
      for (int i = 0; i < nr; ++i) {
        if (pfds[i].revents & (POLLERR | POLLHUP | POLLNVAL)) {
          fprintf(stderr,
                  "cx7_tx_tag: poll error/hangup (revents=0x%x) on %s (rule %d); exiting 3 so systemd restarts\n",
                  (unsigned)pfds[i].revents, ibv_get_device_name(rules[i].ctx->device), i);
          rc = 3;
          g_stop = 1;
          break;
        }
        if (!(pfds[i].revents & POLLIN)) continue;
        struct ibv_async_event ev;
        for (;;) {
          errno = 0;
          int er = ibv_get_async_event(rules[i].ctx, &ev);
          if (er != 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) break;
            fprintf(stderr,
                    "cx7_tx_tag: ibv_get_async_event failed on %s (rule %d): %s (errno=%d); exiting 3 so systemd restarts\n",
                    ibv_get_device_name(rules[i].ctx->device), i, strerror(errno), errno);
            rc = 3;
            g_stop = 1;
            break;
          }
          enum ibv_event_type et = ev.event_type;
          ibv_ack_async_event(&ev);
          const char* es = ibv_event_type_str(et);
          fprintf(stderr, "cx7_tx_tag: async event on %s: %s (%d)\n",
                  ibv_get_device_name(rules[i].ctx->device), es ? es : "?", (int)et);
          if (fatal_event(et)) {
            fprintf(stderr, "cx7_tx_tag: fatal/reset event %s on rule %d; exiting 3 so systemd restarts\n",
                    es ? es : "?", i);
            rc = 3;
            g_stop = 1;
            break;
          }
        }
        if (rc != 0) break;
      }
      if (rc != 0) break;
    }
    free(pfds);
  }
  destroy_rules(rules, nr);
  free(rules);
  return rc;
}
