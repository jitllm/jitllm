package server

import (
	"crypto/tls"
	"crypto/x509"
	"encoding/pem"
	"errors"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestTLSRoundTrip: jitllmd's TLS serves a chat completion, key and all, to
// a client with the default transport's settings (TLS 1.2 and up, the
// certificate verified against its roots and the host it dialled) that
// trusts the certificate; the fingerprint printed is the certificate's. The
// violations: a client that does not trust it, one that dials a name the
// certificate is not for, and plain HTTP to the port all fail.
func TestTLSRoundTrip(t *testing.T) {
	cfg, fp, err := TLS{SelfSigned: true, Hosts: TLSHosts("127.0.0.1:0")}.Config()
	if err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	const key = "sk-test"
	b := &fakeBackend{tokens: []string{"Hel", "lo"}, reason: FinishStop}
	srv := &http.Server{Handler: Guard{APIKey: key, Addr: ln.Addr().String()}.Wrap(CompatHandler(b)), TLSConfig: cfg}
	go srv.ServeTLS(ln, "", "")
	t.Cleanup(func() { srv.Close() })
	url := "https://" + ln.Addr().String() + "/v1/chat/completions"
	body := `{"model":"m","messages":[{"role":"user","content":"hi"}]}`

	der := cfg.Certificates[0].Certificate[0]
	cert, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatal(err)
	}
	trusted := x509.NewCertPool()
	trusted.AddCert(cert)
	client := func(roots *x509.CertPool, name string) *http.Client {
		tr := http.DefaultTransport.(*http.Transport).Clone()
		tr.TLSClientConfig = &tls.Config{RootCAs: roots, ServerName: name}
		return &http.Client{Transport: tr}
	}
	post := func(c *http.Client, url string) (*http.Response, error) {
		req, err := http.NewRequest(http.MethodPost, url, strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Authorization", "Bearer "+key)
		req.Header.Set("Content-Type", "application/json")
		return c.Do(req)
	}

	resp, err := post(client(trusted, ""), url)
	if err != nil {
		t.Fatal(err)
	}
	got, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil || resp.StatusCode != http.StatusOK || !strings.Contains(string(got), `"content":"Hello"`) {
		t.Fatalf("over TLS: %d %s %v", resp.StatusCode, got, err)
	}
	if resp.TLS == nil || Fingerprint(resp.TLS.PeerCertificates[0].Raw) != fp {
		t.Fatalf("the peer's certificate is not the one whose fingerprint %s was printed", fp)
	}

	var unknown x509.UnknownAuthorityError
	if _, err := post(client(nil, ""), url); !errors.As(err, &unknown) {
		t.Errorf("a client that does not trust the certificate: %v, want an unknown authority", err)
	}
	var host x509.HostnameError
	if _, err := post(client(trusted, "elsewhere.example"), url); !errors.As(err, &host) {
		t.Errorf("a client dialling a name the certificate is not for: %v, want a hostname error", err)
	}
	plain, err := post(http.DefaultClient, "http://"+ln.Addr().String()+"/v1/chat/completions")
	if err == nil {
		plain.Body.Close()
		if plain.StatusCode == http.StatusOK {
			t.Errorf("plain HTTP to the TLS port answered 200")
		}
	}

	// The same certificate from files is the same fingerprint.
	dir := t.TempDir()
	keyDER, err := x509.MarshalPKCS8PrivateKey(cfg.Certificates[0].PrivateKey)
	if err != nil {
		t.Fatal(err)
	}
	certFile, keyFile := filepath.Join(dir, "cert.pem"), filepath.Join(dir, "key.pem")
	if err := os.WriteFile(certFile, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(keyFile, pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: keyDER}), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, f, err := (TLS{CertFile: certFile, KeyFile: keyFile}).Config(); err != nil || f != fp {
		t.Errorf("from files: fingerprint %s, %v; want %s", f, err, fp)
	}
	for _, bad := range []TLS{{CertFile: certFile}, {KeyFile: keyFile}, {SelfSigned: true, CertFile: certFile, KeyFile: keyFile}} {
		if _, _, err := bad.Config(); err == nil {
			t.Errorf("%+v: no error", bad)
		}
	}
}
