#ifndef LWIPOPTS_H
#define LWIPOPTS_H

#include "arch/cc.h"

/* Bare-metal, no OS */
#define NO_SYS                  1

/* Disable sequential/socket APIs (require NO_SYS=0) */
#define LWIP_SOCKET             0
#define LWIP_NETCONN            0

/* Memory settings */
#define MEM_ALIGNMENT           4
#define MEM_SIZE                (16 * 1024)
#define MEMP_NUM_PBUF           16
#define PBUF_POOL_SIZE          16

/* Core protocols */
#define LWIP_ARP                1
#define LWIP_ICMP               1
#define LWIP_UDP                1
#define LWIP_TCP                1
#define LWIP_DHCP               1
#define LWIP_DNS                1

/* RFC 2131 Table 5 requires the selected server ID on a broadcast DECLINE.
 * lwIP 2.2.1 already writes the requested IP before invoking this hook. */
#define LWIP_HOOK_DHCP_APPEND_OPTIONS(netif, client, state, msg, type, len) \
    do { \
        if ((type) == DHCP_DECLINE) { \
            *(len) = dhcp_option(*(len), (msg)->options, DHCP_OPTION_SERVER_ID, 4); \
            *(len) = dhcp_option_long(*(len), (msg)->options, \
                lwip_ntohl(ip4_addr_get_u32(ip_2_ip4(&(client)->server_ip_addr)))); \
        } \
    } while (0)

/* IPv4 only */
#define LWIP_IPV4               1
#define LWIP_IPV6               0

/* TCP tuning */
#define TCP_MSS                 1460
#define TCP_WND                 (4 * TCP_MSS)
#define TCP_SND_BUF             (4 * TCP_MSS)

/* Debugging */
#define LWIP_DEBUG              0
#define LWIP_DBG_MIN_LEVEL      LWIP_DBG_LEVEL_ALL
#define LWIP_DBG_TYPES_ON       LWIP_DBG_OFF

#define ETHARP_DEBUG            LWIP_DBG_OFF
#define NETIF_DEBUG             LWIP_DBG_OFF
#define PBUF_DEBUG              LWIP_DBG_OFF
#define IP_DEBUG                LWIP_DBG_OFF
#define DHCP_DEBUG              LWIP_DBG_OFF
#define TCP_DEBUG               LWIP_DBG_OFF
#define TCP_INPUT_DEBUG         LWIP_DBG_OFF
#define TCP_OUTPUT_DEBUG        LWIP_DBG_OFF
#define TCP_RST_DEBUG           LWIP_DBG_OFF
#define TCP_RTO_DEBUG           LWIP_DBG_OFF
#define UDP_DEBUG               LWIP_DBG_OFF

/* Functions */
extern uint32_t lwip_rand(void);
#define LWIP_RAND()             lwip_rand()

#endif /* LWIPOPTS_H */
