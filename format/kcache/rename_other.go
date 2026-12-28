//go:build !windows

package kcache

import "os"

// rename moves a written entry into place over what was there.
func rename(from, to string) error { return os.Rename(from, to) }
