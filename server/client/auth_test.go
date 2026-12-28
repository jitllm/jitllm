package client_test

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"connectrpc.com/connect"

	"github.com/jitllm/jitllm/internal/localserver"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/server"
	"github.com/jitllm/jitllm/server/client"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
	"github.com/jitllm/jitllm/server/gen/jitllm/v1/jitllmv1connect"
)

func guarded(t *testing.T, key string) *httptest.Server {
	t.Helper()
	e := server.New(server.Config{Admit: testdevices.Admit(), ModelDir: t.TempDir(), Version: "v3", Probe: func() ([]server.DeviceInfo, error) { return nil, nil }})
	t.Cleanup(e.Close)
	s := httptest.NewServer(nil)
	s.Config.Handler = server.Guard{APIKey: key, Addr: s.Listener.Addr().String()}.Wrap(e.Handler())
	t.Cleanup(s.Close)
	return s
}

// TestClientSendsItsKey: a keyed jitllmd answers a client that has the key
// on every call, tells one without it apart from an absent one, and the
// generated stubs carry the key too.
func TestClientSendsItsKey(t *testing.T) {
	ctx := context.Background()
	s := guarded(t, "k-3")

	if _, err := client.Discover(ctx, s.URL); !errors.Is(err, localserver.ErrUnauthorized) {
		t.Fatalf("no key: %v, want ErrUnauthorized", err)
	}
	if _, err := client.Discover(ctx, s.URL, localserver.WithAPIKey("bad")); !errors.Is(err, localserver.ErrUnauthorized) {
		t.Fatalf("wrong key: %v", err)
	}
	c, err := client.Discover(ctx, s.URL, localserver.WithAPIKey("k-3"))
	if err != nil || c.Info.GetVersion() != "v3" {
		t.Fatalf("right key: %v %v", c, err)
	}
	if _, err := c.Model.ListModels(ctx, connect.NewRequest(&v1.ListModelsRequest{})); err != nil {
		t.Fatalf("a call after discovery: %v", err)
	}
	// Dial without the key reaches the server and is refused by it.
	_, err = client.Dial(s.URL).Model.ListModels(ctx, connect.NewRequest(&v1.ListModelsRequest{}))
	if connect.CodeOf(err) != connect.CodeUnauthenticated {
		t.Fatalf("an unkeyed call: %v, want unauthenticated", err)
	}
}

// unused is an address no service answers on: a listener that closes every
// connection it takes, held until the test ends. A port picked and let go
// can be bound by another package's server before the probe reaches it.
func unused(t *testing.T) string {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { l.Close() })
	go func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			c.Close()
		}
	}()
	return l.Addr().String()
}

// TestDiscoverFindsAServiceOnTheOldPort: nothing on the default address and a
// jitllmd on the old one is a connection to the old one, marked Legacy; an
// address the caller typed is not swapped.
func TestDiscoverFindsAServiceOnTheOldPort(t *testing.T) {
	ctx := context.Background()
	old := guarded(t, "")
	primary := unused(t)
	pair := localserver.WithDefaults(primary, old.Listener.Addr().String())

	c, err := client.Discover(ctx, "", pair)
	if err != nil || !c.Legacy || c.Info.GetVersion() != "v3" {
		t.Fatalf("Discover: %v, %v", c, err)
	}
	if c, err = client.Discover(ctx, primary, pair); err != nil || !c.Legacy {
		t.Fatalf("Discover(default): %v, %v", c, err)
	}
	if _, err := client.Discover(ctx, unused(t), pair); err == nil {
		t.Fatal("a typed address fell back to the old port")
	}
	// The default answering wins over the old port.
	now := guarded(t, "")
	a := now.Listener.Addr().String()
	if c, err := client.Discover(ctx, a, localserver.WithDefaults(a, old.Listener.Addr().String())); err != nil || c.Legacy {
		// Asked again alone, the default says why it was passed over: an
		// error, or an answer that came too late the first time.
		_, alone := client.Discover(ctx, a)
		t.Fatalf("the default answers: legacy %v, %v; asked alone: %v", c != nil && c.Legacy, err, alone)
	}
	// No address is the default the options name, not the box's.
	if c, err := client.Discover(ctx, "", localserver.WithDefaults(a, old.Listener.Addr().String())); err != nil || c.Legacy {
		t.Fatalf("Discover(\"\") with the default moved: %v, %v", c, err)
	}
}

type slowServer struct {
	jitllmv1connect.UnimplementedTelemetryServiceHandler
}

func (slowServer) GetServerInfo(context.Context, *connect.Request[v1.GetServerInfoRequest]) (*connect.Response[v1.GetServerInfoResponse], error) {
	time.Sleep(localserver.ConnectWait + time.Second)
	return connect.NewResponse(&v1.GetServerInfoResponse{Info: &v1.ServerInfo{ApiVersion: localserver.APIVersion, Version: "slow"}}), nil
}

// TestDiscoverWaitsForASlowDefault: a jitllmd on the default address that
// takes the connection and answers after ConnectWait (a first answer probes
// the devices and builds the manifest) is the one used, not the old port's.
func TestDiscoverWaitsForASlowDefault(t *testing.T) {
	mux := http.NewServeMux()
	mux.Handle(jitllmv1connect.NewTelemetryServiceHandler(slowServer{}))
	s := httptest.NewServer(mux)
	defer s.Close()
	a := s.Listener.Addr().String()
	old := guarded(t, "")

	c, err := client.Discover(context.Background(), a, localserver.WithDefaults(a, old.Listener.Addr().String()))
	if err != nil || c.Legacy || c.Info.GetVersion() != "slow" {
		t.Fatalf("Discover: %v, %v; want the default's slow answer", c, err)
	}
}
