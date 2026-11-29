//go:build baremetal

package sntp

import "time"

func syncSystemClock(resp Response) {
	time.SetWallClockAt(resp.UnixNano, resp.Monotonic)
}
