//go:build !unix

package kcache

import "io/fs"

// private holds where there is no Unix ownership: who may write the
// directory is its access list's to say, and the user's cache directory
// keeps it to the user.
func private(fs.FileInfo) bool { return true }
