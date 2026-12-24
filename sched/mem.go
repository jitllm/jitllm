package sched

import (
	"fmt"
	"strconv"
)

// Mem is a memory figure as a caller states it: Bytes, or Percent of the
// total memory of the device it is for (the host's as HostFree reports it, a
// card's as its driver does). A share is resolved once, against the total
// read where the figure is applied (Of); everything past that compares bytes.
type Mem struct {
	Bytes   uint64
	Percent float64
	// Auto is the figure the consumer sizes itself: whatever room its
	// memory has (a page cache's, engine.NewPageCache).
	Auto bool
}

// Auto is the figure a consumer sizes itself.
func Auto() Mem { return Mem{Auto: true} }

// Bytes is the figure n bytes.
func Bytes(n uint64) Mem { return Mem{Bytes: n} }

// Percent is the figure p percent of the device's total memory.
func Percent(p float64) Mem { return Mem{Percent: p} }

// Zero reports that m states no memory at all.
func (m Mem) Zero() bool { return !m.Auto && m.Bytes == 0 && m.Percent <= 0 }

// Share reports that m is a share of a total, not a byte count.
func (m Mem) Share() bool { return m.Percent > 0 }

// Of is m in bytes on a device of total bytes: Bytes, or Percent of total and
// at least one byte, so a share above zero never resolves to "none". A share
// of an unknown total (0) is 0; a caller resolving one checks Share first.
func (m Mem) Of(total uint64) uint64 {
	switch {
	case !m.Share():
		return m.Bytes
	case total == 0:
		return 0
	}
	return max(uint64(float64(total)*m.Percent/100), 1)
}

// String is m as a flag spells it: "10%", or bytes in GiB ("2.00G").
func (m Mem) String() string {
	if m.Auto {
		return "auto"
	}
	if m.Share() {
		return strconv.FormatFloat(m.Percent, 'f', -1, 64) + "%"
	}
	return fmt.Sprintf("%.2fG", float64(m.Bytes)/(1<<30))
}
