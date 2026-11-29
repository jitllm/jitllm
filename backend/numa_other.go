//go:build !linux

package backend

// preferNode has no policy to set where the OS gives no NUMA placement.
func preferNode(int) (restore func()) { return func() {} }
