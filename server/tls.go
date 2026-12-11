package server

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/hex"
	"errors"
	"fmt"
	"math/big"
	"net"
	"strings"
	"time"
)

// TLS is how the daemon serves TLS, so a key a client sends never crosses
// the network in clear: a certificate and its key from PEM files, or, with
// SelfSigned, a certificate made at start for Hosts, which a client trusts
// by its fingerprint. The zero TLS serves plain HTTP.
type TLS struct {
	CertFile, KeyFile string
	SelfSigned        bool
	// Hosts are the names and addresses a self-signed certificate is for;
	// localhost and the loopback addresses are always among them.
	Hosts []string
}

// On reports whether t serves TLS.
func (t TLS) On() bool { return t.SelfSigned || t.CertFile != "" || t.KeyFile != "" }

// Config is t's server configuration and the SHA-256 fingerprint of the
// certificate it presents, as `openssl x509 -fingerprint -sha256` prints it.
func (t TLS) Config() (*tls.Config, string, error) {
	var cert tls.Certificate
	var err error
	switch {
	case t.SelfSigned && (t.CertFile != "" || t.KeyFile != ""):
		return nil, "", errors.New("tls: a self-signed certificate or a certificate and key from files; give one")
	case t.SelfSigned:
		cert, err = selfSigned(t.Hosts, time.Now())
	case t.CertFile == "" || t.KeyFile == "":
		return nil, "", errors.New("tls: a certificate needs its key, and a key its certificate")
	default:
		cert, err = tls.LoadX509KeyPair(t.CertFile, t.KeyFile)
	}
	if err != nil {
		return nil, "", fmt.Errorf("tls: %w", err)
	}
	return &tls.Config{Certificates: []tls.Certificate{cert}, MinVersion: tls.VersionTLS12},
		Fingerprint(cert.Certificate[0]), nil
}

// Fingerprint is a DER certificate's SHA-256, colon-separated upper-case hex.
func Fingerprint(der []byte) string {
	sum := sha256.Sum256(der)
	h := strings.ToUpper(hex.EncodeToString(sum[:]))
	var b strings.Builder
	for i := 0; i < len(h); i += 2 {
		if i > 0 {
			b.WriteByte(':')
		}
		b.WriteString(h[i : i+2])
	}
	return b.String()
}

// TLSHosts are the names a self-signed certificate for addr is for: its
// host, or every address of this machine's interfaces when it names none
// (":4242" listens on all of them).
func TLSHosts(addr string) []string {
	host, _, err := net.SplitHostPort(addr)
	if err == nil && host != "" && host != "0.0.0.0" && host != "::" {
		return []string{host}
	}
	var out []string
	ifs, err := net.InterfaceAddrs()
	if err != nil {
		return nil
	}
	for _, a := range ifs {
		if n, ok := a.(*net.IPNet); ok {
			out = append(out, n.IP.String())
		}
	}
	return out
}

// selfSigned makes a P-256 certificate for hosts and the loopback names,
// valid for a year from now.
func selfSigned(hosts []string, now time.Time) (tls.Certificate, error) {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return tls.Certificate{}, err
	}
	serial, err := rand.Int(rand.Reader, new(big.Int).Lsh(big.NewInt(1), 127))
	if err != nil {
		return tls.Certificate{}, err
	}
	tpl := &x509.Certificate{
		SerialNumber:          serial,
		Subject:               pkix.Name{CommonName: "jitllmd"},
		NotBefore:             now.Add(-time.Hour),
		NotAfter:              now.AddDate(1, 0, 0),
		KeyUsage:              x509.KeyUsageDigitalSignature | x509.KeyUsageCertSign,
		ExtKeyUsage:           []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		BasicConstraintsValid: true,
		IsCA:                  true,
	}
	seen := map[string]bool{}
	for _, h := range append([]string{"localhost", "127.0.0.1", "::1"}, hosts...) {
		ip := net.ParseIP(h)
		if ip != nil {
			h = ip.String()
		}
		if h == "" || seen[h] {
			continue
		}
		seen[h] = true
		if ip != nil {
			tpl.IPAddresses = append(tpl.IPAddresses, ip)
		} else {
			tpl.DNSNames = append(tpl.DNSNames, h)
		}
	}
	der, err := x509.CreateCertificate(rand.Reader, tpl, tpl, &key.PublicKey, key)
	if err != nil {
		return tls.Certificate{}, err
	}
	return tls.Certificate{Certificate: [][]byte{der}, PrivateKey: key}, nil
}
