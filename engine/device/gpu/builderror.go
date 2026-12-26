package gpu

import (
	"errors"
	"fmt"
)

// BuildError is a kernel that did not build on a device. Layer is the block
// whose call needed the kernel, or -1 where the code that failed did not know.
type BuildError struct {
	Layer int
	Err   error
}

func (e *BuildError) Error() string {
	if e.Layer < 0 {
		return e.Err.Error()
	}
	return fmt.Sprintf("block %d: a kernel did not build on the device: %v", e.Layer, e.Err)
}

func (e *BuildError) Unwrap() error { return e.Err }

// IsBuildError reports whether err is, or wraps, a BuildError.
func IsBuildError(err error) bool {
	var b *BuildError
	return errors.As(err, &b)
}
