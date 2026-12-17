// Package npz writes NumPy's .npz archive: a zip of .npy arrays, stored
// uncompressed as numpy.savez writes them.
package npz

import (
	"archive/zip"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
)

// Array is one float32 array of an archive: its name (the entry is
// Name.npy) and its shape, C order.
type Array struct {
	Name  string
	Shape []int
	Data  []float32
}

// Write writes arrays to w as an .npz archive, in order.
func Write(w io.Writer, arrays []Array) error {
	z := zip.NewWriter(w)
	for _, a := range arrays {
		n := 1
		for _, d := range a.Shape {
			n *= d
		}
		if n != len(a.Data) {
			return fmt.Errorf("npz: %s is %d values, and its shape %v holds %d", a.Name, len(a.Data), a.Shape, n)
		}
		f, err := z.CreateHeader(&zip.FileHeader{Name: a.Name + ".npy", Method: zip.Store})
		if err != nil {
			return err
		}
		if _, err := f.Write(header(a.Shape)); err != nil {
			return err
		}
		b := make([]byte, 4*len(a.Data))
		for i, x := range a.Data {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
		}
		if _, err := f.Write(b); err != nil {
			return err
		}
	}
	return z.Close()
}

// header is a version 1.0 .npy header of little-endian float32 values of
// shape, padded with spaces to a multiple of 64 bytes and ended by a newline.
func header(shape []int) []byte {
	dims := make([]string, len(shape))
	for i, d := range shape {
		dims[i] = strconv.Itoa(d)
	}
	t := strings.Join(dims, ", ")
	if len(shape) == 1 {
		t += ","
	}
	dict := "{'descr': '<f4', 'fortran_order': False, 'shape': (" + t + "), }"
	n := 10 + len(dict) + 1
	dict += strings.Repeat(" ", (64-n%64)%64) + "\n"
	b := []byte("\x93NUMPY\x01\x00")
	b = binary.LittleEndian.AppendUint16(b, uint16(len(dict)))
	return append(b, dict...)
}

// Read reads the float32 arrays of an .npz archive of size bytes, in its
// order; an array of another type or order is refused.
func Read(r io.ReaderAt, size int64) ([]Array, error) {
	z, err := zip.NewReader(r, size)
	if err != nil {
		return nil, err
	}
	var out []Array
	for _, f := range z.File {
		name, ok := strings.CutSuffix(f.Name, ".npy")
		if !ok {
			return nil, fmt.Errorf("npz: %s is not an array", f.Name)
		}
		rc, err := f.Open()
		if err != nil {
			return nil, err
		}
		b, err := io.ReadAll(rc)
		rc.Close()
		if err != nil {
			return nil, err
		}
		a, err := array(name, b)
		if err != nil {
			return nil, err
		}
		out = append(out, a)
	}
	return out, nil
}

// array is the .npy array b, named name.
func array(name string, b []byte) (Array, error) {
	if len(b) < 10 || string(b[:6]) != "\x93NUMPY" || b[6] != 1 {
		return Array{}, fmt.Errorf("npz: %s is not a version 1 .npy array", name)
	}
	n := int(binary.LittleEndian.Uint16(b[8:]))
	if len(b) < 10+n {
		return Array{}, fmt.Errorf("npz: %s's header runs past it", name)
	}
	h := string(b[10 : 10+n])
	if !strings.Contains(h, "'descr': '<f4'") || !strings.Contains(h, "'fortran_order': False") {
		return Array{}, fmt.Errorf("npz: %s is %s, and only little-endian float32 in C order is read", name, strings.TrimSpace(h))
	}
	_, s, ok := strings.Cut(h, "'shape': (")
	s, _, ok2 := strings.Cut(s, ")")
	if !ok || !ok2 {
		return Array{}, fmt.Errorf("npz: %s states no shape", name)
	}
	a := Array{Name: name}
	count := 1
	for _, d := range strings.Split(s, ",") {
		if d = strings.TrimSpace(d); d == "" {
			continue
		}
		x, err := strconv.Atoi(d)
		if err != nil || x < 0 {
			return Array{}, fmt.Errorf("npz: %s's shape (%s)", name, s)
		}
		a.Shape = append(a.Shape, x)
		count *= x
	}
	body := b[10+n:]
	if len(body) != 4*count {
		return Array{}, fmt.Errorf("npz: %s holds %d bytes, and its shape %v %d", name, len(body), a.Shape, 4*count)
	}
	a.Data = make([]float32, count)
	for i := range a.Data {
		a.Data[i] = math.Float32frombits(binary.LittleEndian.Uint32(body[4*i:]))
	}
	return a, nil
}
