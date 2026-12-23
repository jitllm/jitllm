package main

import "fmt"

// printSeries is a policy's mean missed MB a decode step over windows of
// steps counted from the first, where a prompt's sweep of every block's
// experts has left the space and decode has yet to take it back.
func printSeries(space string, c cache, gb float64, r *result) {
	policy := c.name()
	bounds := []int{16, 64, 256, 1 << 30}
	fmt.Printf("| series | %s | %s | %.1f |", space, policy, gb)
	lo := 0
	for _, hi := range bounds {
		if lo >= len(r.missBytes) {
			fmt.Print(" - |")
			lo = hi
			continue
		}
		xs := r.missBytes[lo:min(hi, len(r.missBytes))]
		fmt.Printf(" %.1f |", mean(xs)/1e6)
		lo = hi
	}
	if rs, ok := c.(*reseedCache); ok {
		fmt.Printf(" refill %.2f GB |", float64(rs.loaded)/1e9)
	}
	fmt.Println()
}
