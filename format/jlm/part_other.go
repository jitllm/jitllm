//go:build !unix

package jlm

import "os"

// allocated is the file's size where no allocation count is available.
func allocated(fi os.FileInfo) int64 { return fi.Size() }
