// Package lwip implements an IPv4 network backend using lwIP's raw API.
// Import net/backend/lwip/bind to connect it to the net package.
//
// TCP listeners and connections share a fixed table of 16 slots. Each listener
// has a four-entry accept ring; each connection retains at most eight received
// pbuf chains. Queue limits and lwIP's own PCB/pbuf pools bound memory use. Full
// accept queues reject new connections; full receive queues apply backpressure
// without dropping stream bytes. Receive buffers are freed as Read consumes them.
//
// After initialization, backend listen/accept/close and TCP receive bookkeeping
// allocate no Go heap memory on successful paths. Core requests reuse a channel
// and static storage; transmit staging buffers are allocated per interface.
// lwIP still consumes its configured C pools. Public net listener/connection
// wrappers, notifications, deadlines, and outbound dial setup may allocate.
package lwip
