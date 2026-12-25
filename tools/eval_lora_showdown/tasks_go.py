"""Go showdown tasks (10): single-package modules graded by a hidden test under the race detector."""

from __future__ import annotations

from common import d, go_task


def _t(family: str, category: str, pkg: str, spec: str, files: dict, reference: dict, smoke: str, hidden: str) -> dict:
    h, v = go_task(sorted(files), hidden, pkg)
    spec = d(spec).rstrip() + ("\n\nGo with only the standard library; there is no network. Self-test: `go test -race ./...`. Hidden "
                               "tests replace your `_test.go` files and run with `-race`; only non-test `.go` files "
                               "listed in this spec are graded.\n")
    ws = {"go.mod": f"module {pkg}\n\ngo 1.22\n", **files, "smoke_test.go": f"package {pkg}\n\n" + d(smoke)}
    return {"family": family, "category": category, "spec": spec, "workspace": ws, "reference": reference,
            "hidden": h, "verify": v}


TASKS: list[dict] = []

# ------------------------------------------------------------------------------------------------- 0 worker pool
_WP_BUG = d('''
    package pool

    import "context"

    // Job computes one result.
    type Job func(ctx context.Context) (int, error)

    // RunAll runs jobs on `workers` goroutines and returns results in job order.
    func RunAll(ctx context.Context, jobs []Job, workers int) ([]int, error) {
    	results := make([]int, len(jobs))
    	var firstErr error
    	done := make(chan struct{})
    	for i, j := range jobs {
    		go func(i int, j Job) {
    			v, err := j(ctx)
    			if err != nil {
    				firstErr = err
    			}
    			results[i] = v
    			done <- struct{}{}
    		}(i, j)
    	}
    	for range jobs {
    		<-done
    	}
    	return results, firstErr
    }
''')
_WP_FIX = d('''
    package pool

    import (
    	"context"
    	"errors"
    	"sync"
    )

    // Job computes one result.
    type Job func(ctx context.Context) (int, error)

    // ErrWorkers is returned for a non-positive worker count.
    var ErrWorkers = errors.New("pool: workers must be positive")

    // RunAll runs jobs on `workers` goroutines and returns results in job order.
    func RunAll(ctx context.Context, jobs []Job, workers int) ([]int, error) {
    	if workers <= 0 {
    		return nil, ErrWorkers
    	}
    	ctx, cancel := context.WithCancel(ctx)
    	defer cancel()
    	results := make([]int, len(jobs))
    	var (
    		mu       sync.Mutex
    		firstErr error
    		wg       sync.WaitGroup
    	)
    	idx := make(chan int)
    	if workers > len(jobs) {
    		workers = len(jobs)
    	}
    	for w := 0; w < workers; w++ {
    		wg.Add(1)
    		go func() {
    			defer wg.Done()
    			for i := range idx {
    				v, err := jobs[i](ctx)
    				if err != nil {
    					mu.Lock()
    					if firstErr == nil {
    						firstErr = err
    						cancel()
    					}
    					mu.Unlock()
    					continue
    				}
    				results[i] = v
    			}
    		}()
    	}
    feed:
    	for i := range jobs {
    		select {
    		case <-ctx.Done():
    			break feed
    		case idx <- i:
    		}
    	}
    	close(idx)
    	wg.Wait()
    	mu.Lock()
    	defer mu.Unlock()
    	if firstErr != nil {
    		return nil, firstErr
    	}
    	if err := ctx.Err(); err != nil {
    		return nil, err
    	}
    	return results, nil
    }
''')
TASKS.append(_t("bounded-workers", "multi-bug", "pool", '''
    # pool: make RunAll a real bounded worker pool

    `RunAll(ctx, jobs, workers)` in `pool.go` starts one goroutine per job, races on its result variables and keeps
    running everything after a failure. Required:

    - At most `workers` jobs run at the same time; `workers <= 0` returns `ErrWorkers` (exported sentinel) without
      running anything. Jobs are started in index order. With no error, return the results in job order.
    - The first job error cancels the context passed to every job, no further jobs are started, and `RunAll`
      returns `nil` and that first error after every running job has returned.
    - If the parent context is cancelled before all jobs were started, stop starting jobs and return
      `nil, ctx.Err()` (unless a job error happened first).
    - `RunAll` never leaks goroutines: when it returns, every goroutine it started has finished.
    - It must be free of data races (`go test -race`).
''', {"pool.go": _WP_BUG}, {"pool.go": _WP_FIX}, '''
    import (
    	"context"
    	"testing"
    )

    func TestSmoke(t *testing.T) {
    	jobs := []Job{func(context.Context) (int, error) { return 1, nil }, func(context.Context) (int, error) { return 2, nil }}
    	got, err := RunAll(context.Background(), jobs, 2)
    	if err != nil || got[0] != 1 || got[1] != 2 {
    		t.Fatal(got, err)
    	}
    }
''', '''
    import (
    	"context"
    	"errors"
    	"fmt"
    	"runtime"
    	"sync/atomic"
    	"testing"
    	"time"
    )

    func TestHidden(t *testing.T) {
    	base := runtime.NumGoroutine()
    	if _, err := RunAll(context.Background(), nil, 0); !errors.Is(err, ErrWorkers) {
    		t.Fatalf("workers=0: %v", err)
    	}
    	got, err := RunAll(context.Background(), nil, 3)
    	if err != nil || len(got) != 0 {
    		t.Fatalf("empty: %v %v", got, err)
    	}
    	var active, peak int64
    	jobs := make([]Job, 40)
    	for i := range jobs {
    		i := i
    		jobs[i] = func(ctx context.Context) (int, error) {
    			n := atomic.AddInt64(&active, 1)
    			for {
    				p := atomic.LoadInt64(&peak)
    				if n <= p || atomic.CompareAndSwapInt64(&peak, p, n) {
    					break
    				}
    			}
    			time.Sleep(time.Millisecond * time.Duration(1+i%3))
    			atomic.AddInt64(&active, -1)
    			return i * i, nil
    		}
    	}
    	res, err := RunAll(context.Background(), jobs, 4)
    	if err != nil {
    		t.Fatal(err)
    	}
    	for i, v := range res {
    		if v != i*i {
    			t.Fatalf("result %d = %d", i, v)
    		}
    	}
    	if peak > 4 || peak < 2 {
    		t.Fatalf("peak concurrency %d", peak)
    	}
    	boom := errors.New("boom")
    	var started, sawCancel int64
    	fail := make([]Job, 50)
    	for i := range fail {
    		i := i
    		fail[i] = func(ctx context.Context) (int, error) {
    			atomic.AddInt64(&started, 1)
    			if i == 3 {
    				return 0, boom
    			}
    			select {
    			case <-ctx.Done():
    				atomic.AddInt64(&sawCancel, 1)
    				return 0, ctx.Err()
    			case <-time.After(2 * time.Second):
    				return i, nil
    			}
    		}
    	}
    	t0 := time.Now()
    	res, err = RunAll(context.Background(), fail, 5)
    	if err != boom || res != nil {
    		t.Fatalf("want boom, got %v %v", res, err)
    	}
    	if time.Since(t0) > time.Second {
    		t.Fatalf("failure did not cancel running jobs")
    	}
    	if s := atomic.LoadInt64(&started); s > 9 {
    		t.Fatalf("started %d jobs after the failure", s)
    	}
    	if atomic.LoadInt64(&sawCancel) == 0 {
    		t.Fatalf("running jobs never saw cancellation")
    	}
    	ctx, cancel := context.WithCancel(context.Background())
    	var ran int64
    	slow := make([]Job, 30)
    	for i := range slow {
    		slow[i] = func(c context.Context) (int, error) {
    			if atomic.AddInt64(&ran, 1) == 2 {
    				cancel()
    			}
    			<-c.Done()
    			return 1, nil
    		}
    	}
    	res, err = RunAll(ctx, slow, 2)
    	if !errors.Is(err, context.Canceled) || res != nil {
    		t.Fatalf("parent cancel: %v %v", res, err)
    	}
    	if r := atomic.LoadInt64(&ran); r > 4 {
    		t.Fatalf("kept starting jobs after cancel: %d", r)
    	}
    	time.Sleep(50 * time.Millisecond)
    	if n := runtime.NumGoroutine(); n > base+2 {
    		t.Fatalf("goroutine leak: %d -> %d", base, n)
    	}
    	_ = fmt.Sprint()
    }
'''))

# ------------------------------------------------------------------------------------------------- 1 ttl cache
_TTL_BUG = d('''
    package ttlcache

    import (
    	"sync"
    	"time"
    )

    // Clock returns the current time (injected for tests).
    type Clock func() time.Time

    type entry struct {
    	val     string
    	expires time.Time
    }

    // Cache is a string cache with per-entry time-to-live.
    type Cache struct {
    	mu    sync.Mutex
    	now   Clock
    	items map[string]entry
    }

    func New(now Clock) *Cache {
    	return &Cache{now: now, items: map[string]entry{}}
    }

    func (c *Cache) Set(key, val string, ttl time.Duration) {
    	c.items[key] = entry{val, c.now().Add(ttl)}
    }

    func (c *Cache) Get(key string) (string, bool) {
    	e, ok := c.items[key]
    	return e.val, ok
    }

    // GetOrLoad returns the cached value or calls load once and caches its result.
    func (c *Cache) GetOrLoad(key string, ttl time.Duration, load func() (string, error)) (string, error) {
    	if v, ok := c.Get(key); ok {
    		return v, nil
    	}
    	v, err := load()
    	c.Set(key, v, ttl)
    	return v, err
    }

    func (c *Cache) Len() int {
    	return len(c.items)
    }
''')
_TTL_FIX = d('''
    package ttlcache

    import (
    	"sync"
    	"time"
    )

    // Clock returns the current time (injected for tests).
    type Clock func() time.Time

    type entry struct {
    	val     string
    	expires time.Time
    }

    type call struct {
    	done chan struct{}
    	val  string
    	err  error
    }

    // Cache is a string cache with per-entry time-to-live.
    type Cache struct {
    	mu       sync.Mutex
    	now      Clock
    	items    map[string]entry
    	inflight map[string]*call
    }

    func New(now Clock) *Cache {
    	return &Cache{now: now, items: map[string]entry{}, inflight: map[string]*call{}}
    }

    func (c *Cache) Set(key, val string, ttl time.Duration) {
    	c.mu.Lock()
    	defer c.mu.Unlock()
    	c.setLocked(key, val, ttl)
    }

    func (c *Cache) setLocked(key, val string, ttl time.Duration) {
    	if ttl <= 0 {
    		delete(c.items, key)
    		return
    	}
    	c.items[key] = entry{val, c.now().Add(ttl)}
    }

    func (c *Cache) getLocked(key string) (string, bool) {
    	e, ok := c.items[key]
    	if !ok {
    		return "", false
    	}
    	if !c.now().Before(e.expires) {
    		delete(c.items, key)
    		return "", false
    	}
    	return e.val, true
    }

    func (c *Cache) Get(key string) (string, bool) {
    	c.mu.Lock()
    	defer c.mu.Unlock()
    	return c.getLocked(key)
    }

    func (c *Cache) Delete(key string) {
    	c.mu.Lock()
    	defer c.mu.Unlock()
    	delete(c.items, key)
    }

    // GetOrLoad returns the cached value or calls load once and caches its result.
    func (c *Cache) GetOrLoad(key string, ttl time.Duration, load func() (string, error)) (string, error) {
    	c.mu.Lock()
    	if v, ok := c.getLocked(key); ok {
    		c.mu.Unlock()
    		return v, nil
    	}
    	if cl, ok := c.inflight[key]; ok {
    		c.mu.Unlock()
    		<-cl.done
    		return cl.val, cl.err
    	}
    	cl := &call{done: make(chan struct{})}
    	c.inflight[key] = cl
    	c.mu.Unlock()

    	func() {
    		defer func() {
    			if r := recover(); r != nil {
    				cl.err = &PanicError{Value: r}
    			}
    		}()
    		cl.val, cl.err = load()
    	}()

    	c.mu.Lock()
    	delete(c.inflight, key)
    	if cl.err == nil {
    		c.setLocked(key, cl.val, ttl)
    	} else {
    		cl.val = ""
    	}
    	c.mu.Unlock()
    	close(cl.done)
    	return cl.val, cl.err
    }

    // PanicError reports a loader that panicked.
    type PanicError struct{ Value any }

    func (p *PanicError) Error() string { return "ttlcache: loader panicked" }

    // Len counts entries that have not expired.
    func (c *Cache) Len() int {
    	c.mu.Lock()
    	defer c.mu.Unlock()
    	n := 0
    	now := c.now()
    	for k, e := range c.items {
    		if now.Before(e.expires) {
    			n++
    		} else {
    			delete(c.items, k)
    		}
    	}
    	return n
    }
''')
TASKS.append(_t("ttl-singleflight", "multi-bug-extend", "ttlcache", '''
    # ttlcache: fix expiry, locking and duplicate loads

    `ttlcache.go` is a string cache with an injected clock. It never expires entries, races under concurrent use,
    caches loader errors and calls the loader many times for the same key. Required:

    - `Set(key, val, ttl)`: the entry is valid while `now < set_time + ttl`; `ttl <= 0` removes the key.
      `Get` reports a miss for expired entries. New: `Delete(key)`.
    - `Len()` counts only unexpired entries.
    - `GetOrLoad(key, ttl, load)`: return a valid cached value without calling `load`. Otherwise call `load`
      exactly once even if many goroutines ask for the same key concurrently: all of them wait for that one call
      and get its result. Different keys load in parallel (one slow loader must not block other keys or `Get`).
      A successful result is cached with `ttl`; an error is returned to every waiter (with an empty value) and is
      NOT cached, so the next call loads again. A panicking loader must not deadlock waiters: they all receive a
      `*PanicError` (exported type implementing `error`) and the panic is not cached.
    - Everything must be safe under `go test -race`.
''', {"ttlcache.go": _TTL_BUG}, {"ttlcache.go": _TTL_FIX}, '''
    import (
    	"testing"
    	"time"
    )

    func TestSmoke(t *testing.T) {
    	now := time.Unix(0, 0)
    	c := New(func() time.Time { return now })
    	c.Set("a", "1", time.Minute)
    	if v, ok := c.Get("a"); !ok || v != "1" {
    		t.Fatal(v, ok)
    	}
    }
''', '''
    import (
    	"errors"
    	"fmt"
    	"sync"
    	"sync/atomic"
    	"testing"
    	"time"
    )

    type fakeClock struct {
    	mu sync.Mutex
    	t  time.Time
    }

    func (f *fakeClock) now() time.Time { f.mu.Lock(); defer f.mu.Unlock(); return f.t }
    func (f *fakeClock) add(d time.Duration) { f.mu.Lock(); f.t = f.t.Add(d); f.mu.Unlock() }

    func TestHidden(t *testing.T) {
    	fc := &fakeClock{t: time.Unix(1000, 0)}
    	c := New(fc.now)
    	c.Set("a", "1", 10*time.Second)
    	c.Set("b", "2", 20*time.Second)
    	c.Set("z", "x", 0)
    	if _, ok := c.Get("z"); ok || c.Len() != 2 {
    		t.Fatal("ttl 0 must not store")
    	}
    	fc.add(9 * time.Second)
    	if v, ok := c.Get("a"); !ok || v != "1" {
    		t.Fatal("a expired early")
    	}
    	fc.add(time.Second)
    	if _, ok := c.Get("a"); ok {
    		t.Fatal("a must expire at exactly 10s")
    	}
    	if c.Len() != 1 {
    		t.Fatalf("Len = %d", c.Len())
    	}
    	c.Set("b", "x", -time.Second)
    	if _, ok := c.Get("b"); ok {
    		t.Fatal("negative ttl must delete")
    	}
    	c.Set("d", "4", time.Hour)
    	c.Delete("d")
    	c.Delete("nope")
    	if c.Len() != 0 {
    		t.Fatal("delete")
    	}
    	var calls int64
    	release := make(chan struct{})
    	var wg sync.WaitGroup
    	results := make([]string, 50)
    	for i := 0; i < 50; i++ {
    		wg.Add(1)
    		go func(i int) {
    			defer wg.Done()
    			v, err := c.GetOrLoad("k", time.Minute, func() (string, error) {
    				atomic.AddInt64(&calls, 1)
    				<-release
    				return "loaded", nil
    			})
    			if err != nil {
    				t.Error(err)
    			}
    			results[i] = v
    		}(i)
    	}
    	time.Sleep(50 * time.Millisecond)
    	// another key and Get must not be blocked by the slow loader
    	doneOther := make(chan struct{})
    	go func() {
    		v, _ := c.GetOrLoad("other", time.Minute, func() (string, error) { return "o", nil })
    		_, _ = c.Get("k")
    		if v != "o" {
    			t.Error("other key")
    		}
    		close(doneOther)
    	}()
    	select {
    	case <-doneOther:
    	case <-time.After(2 * time.Second):
    		t.Fatal("other keys blocked by a slow loader")
    	}
    	close(release)
    	wg.Wait()
    	if calls != 1 {
    		t.Fatalf("loader called %d times", calls)
    	}
    	for _, r := range results {
    		if r != "loaded" {
    			t.Fatal("waiter got", r)
    		}
    	}
    	if v, err := c.GetOrLoad("k", time.Minute, func() (string, error) { return "again", nil }); v != "loaded" || err != nil {
    		t.Fatal("cached value not used")
    	}
    	bad := errors.New("db down")
    	n := 0
    	for i := 0; i < 2; i++ {
    		v, err := c.GetOrLoad("e", time.Minute, func() (string, error) { n++; return "partial", bad })
    		if err != bad || v != "" {
    			t.Fatal("error result", v, err)
    		}
    	}
    	if n != 2 {
    		t.Fatal("errors must not be cached")
    	}
    	var pwg sync.WaitGroup
    	gate := make(chan struct{})
    	errs := make([]error, 5)
    	for i := 0; i < 5; i++ {
    		pwg.Add(1)
    		go func(i int) {
    			defer pwg.Done()
    			_, errs[i] = c.GetOrLoad("p", time.Minute, func() (string, error) { <-gate; panic("kaboom") })
    		}(i)
    	}
    	time.Sleep(30 * time.Millisecond)
    	close(gate)
    	ch := make(chan struct{})
    	go func() { pwg.Wait(); close(ch) }()
    	select {
    	case <-ch:
    	case <-time.After(2 * time.Second):
    		t.Fatal("panicking loader deadlocked waiters")
    	}
    	for _, e := range errs {
    		var pe *PanicError
    		if !errors.As(e, &pe) {
    			t.Fatal("want *PanicError, got", e)
    		}
    	}
    	if v, err := c.GetOrLoad("p", time.Minute, func() (string, error) { return "fine", nil }); v != "fine" || err != nil {
    		t.Fatal("panic was cached")
    	}
    	fc.add(time.Minute)
    	if _, ok := c.Get("k"); ok {
    		t.Fatal("loaded value must expire")
    	}
    	_ = fmt.Sprint()
    }
'''))

# ------------------------------------------------------------------------------------------------- 2 byte sizes
_BS_STUB = d('''
    package bytesize

    import "errors"

    // ErrSyntax and ErrRange are returned by Parse.
    var (
    	ErrSyntax = errors.New("bytesize: invalid syntax")
    	ErrRange  = errors.New("bytesize: value out of range")
    )

    // Parse converts strings such as "1.5 GiB" or "200kB" to a byte count.
    func Parse(s string) (int64, error) {
    	return 0, ErrSyntax
    }

    // Format renders n bytes with SI (iec=false) or IEC (iec=true) units.
    func Format(n int64, iec bool) string {
    	return ""
    }
''')
_BS_FIX = d('''
    package bytesize

    import (
    	"errors"
    	"math/big"
    	"regexp"
    	"strings"
    )

    // ErrSyntax and ErrRange are returned by Parse.
    var (
    	ErrSyntax = errors.New("bytesize: invalid syntax")
    	ErrRange  = errors.New("bytesize: value out of range")
    )

    var units = map[string]int64{"B": 1, "kB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12, "PB": 1e15, "EB": 1e18,
    	"KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30, "TiB": 1 << 40, "PiB": 1 << 50, "EiB": 1 << 60}

    var re = regexp.MustCompile(`^([0-9]+)(?:\\.([0-9]+))? ?([A-Za-z]*)$`)

    // Parse converts strings such as "1.5 GiB" or "200kB" to a byte count.
    func Parse(s string) (int64, error) {
    	m := re.FindStringSubmatch(s)
    	if m == nil {
    		return 0, ErrSyntax
    	}
    	unit := m[3]
    	if unit == "" {
    		if strings.HasSuffix(s, " ") {
    			return 0, ErrSyntax
    		}
    		unit = "B"
    	}
    	mult, ok := units[unit]
    	if !ok {
    		return 0, ErrSyntax
    	}
    	num, _ := new(big.Int).SetString(m[1]+m[2], 10)
    	den := new(big.Int).Exp(big.NewInt(10), big.NewInt(int64(len(m[2]))), nil)
    	num.Mul(num, big.NewInt(mult))
    	q, r := new(big.Int).QuoRem(num, den, new(big.Int))
    	if r.Sign() != 0 {
    		return 0, ErrSyntax
    	}
    	if !q.IsInt64() {
    		return 0, ErrRange
    	}
    	return q.Int64(), nil
    }

    // Format renders n bytes with SI (iec=false) or IEC (iec=true) units.
    func Format(n int64, iec bool) string {
    	neg := n < 0
    	mag := new(big.Int).Abs(big.NewInt(n))
    	names := []string{"B", "kB", "MB", "GB", "TB", "PB", "EB"}
    	base := int64(1000)
    	if iec {
    		names = []string{"B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"}
    		base = 1024
    	}
    	sign := ""
    	if neg {
    		sign = "-"
    	}
    	if mag.Cmp(big.NewInt(base)) < 0 {
    		return sign + mag.String() + " B"
    	}
    	unit := 1
    	div := new(big.Int).SetInt64(base)
    	for unit < len(names)-1 {
    		next := new(big.Int).Mul(div, big.NewInt(base))
    		if mag.Cmp(next) < 0 {
    			break
    		}
    		div = next
    		unit++
    	}
    	for {
    		// hundredths = round(mag * 100 / div), ties away from zero
    		num := new(big.Int).Mul(mag, big.NewInt(100))
    		num.Add(num, new(big.Int).Quo(div, big.NewInt(2)))
    		h := new(big.Int).Quo(num, div)
    		if h.Cmp(big.NewInt(base*100)) >= 0 && unit < len(names)-1 {
    			div = new(big.Int).Mul(div, big.NewInt(base))
    			unit++
    			continue
    		}
    		ip := new(big.Int).Quo(h, big.NewInt(100)).String()
    		fp := new(big.Int).Rem(h, big.NewInt(100)).Int64()
    		s := ip
    		if fp != 0 {
    			frac := strings.TrimRight(string([]byte{byte('0' + fp/10), byte('0' + fp%10)}), "0")
    			s += "." + frac
    		}
    		return sign + s + " " + names[unit]
    	}
    }
''')
TASKS.append(_t("byte-size", "implement", "bytesize", '''
    # bytesize: parse and format human-readable sizes

    Implement `Parse` and `Format` in `bytesize.go`.

    `Parse(s)` accepts a non-negative decimal number (`12`, `1.5`, `0.001`; digits are required on both sides of a
    `.`), then at most one space, then an optional case-sensitive unit: `B`, SI `kB MB GB TB PB EB` (powers of
    1000) or IEC `KiB MiB GiB TiB PiB EiB` (powers of 1024). No unit means bytes. Anything else (signs, `1.`,
    `.5`, `1e3`, two spaces, `KB`, `mb`, trailing text) is `ErrSyntax`. The result must be a whole number of bytes,
    computed exactly (no floating point: `0.1 kB` is 100, `1.0001 kB` is `ErrSyntax`). A result above
    `math.MaxInt64` is `ErrRange`.

    `Format(n, iec)` picks the largest unit (SI or IEC) not larger than `|n|`, prints the value rounded to two
    decimals (ties away from zero) with trailing zeros and a trailing `.` removed, a space and the unit:
    `999 B`, `1 kB`, `1.5 KiB`, `1023.99 KiB`. If rounding reaches the next unit it moves up
    (`1048575` IEC is `1 MiB`). Values below one kilo/kibi-unit are printed exactly in `B`. Negative values get a
    leading `-`; `math.MinInt64` must work.
''', {"bytesize.go": _BS_STUB}, {"bytesize.go": _BS_FIX}, '''
    import "testing"

    func TestSmoke(t *testing.T) {
    	if n, err := Parse("2 KiB"); err != nil || n != 2048 {
    		t.Fatal(n, err)
    	}
    }
''', '''
    import (
    	"errors"
    	"fmt"
    	"math"
    	"testing"
    )

    func TestHidden(t *testing.T) {
    	ok := map[string]int64{"0": 0, "12": 12, "12B": 12, "12 B": 12, "1kB": 1000, "1.5 KiB": 1536, "0.1 kB": 100,
    		"2.5MB": 2500000, "1GiB": 1 << 30, "0.001 kB": 1, "8 EiB": -1, "7.99 EiB": 0, "9.223372036854775807 EB": math.MaxInt64,
    		"1.25 TiB": 1374389534720, "0.5 B": -1, "000 kB": 0, "1.000 MB": 1000000, "3 PB": 3e15}
    	for in, want := range ok {
    		got, err := Parse(in)
    		switch {
    		case in == "8 EiB":
    			if !errors.Is(err, ErrRange) {
    				t.Errorf("%q: want ErrRange, got %v %v", in, got, err)
    			}
    		case in == "0.5 B":
    			if !errors.Is(err, ErrSyntax) {
    				t.Errorf("%q: want ErrSyntax, got %v %v", in, got, err)
    			}
    		case in == "7.99 EiB":
    			if err == nil {
    				t.Errorf("%q: 7.99 EiB is not a whole number of bytes", in)
    			}
    		default:
    			if err != nil || got != want {
    				t.Errorf("Parse(%q) = %d, %v; want %d", in, got, err, want)
    			}
    		}
    	}
    	for _, bad := range []string{"", " 1", "1 ", "1  kB", "-1", "+1", "1.", ".5", "1e3", "1 KB", "1 mb", "1 kb", "1kBx", "1,5 kB",
    		"1.0001 kB", "1 B B", "12 iB", "0x10", "1.5.2 kB", "١ kB"} {
    		if _, err := Parse(bad); err == nil {
    			t.Errorf("Parse(%q) should fail", bad)
    		}
    	}
    	if _, err := Parse("10 EB"); !errors.Is(err, ErrRange) {
    		t.Error("10 EB must be ErrRange")
    	}
    	if _, err := Parse("99999999999999999999999"); !errors.Is(err, ErrRange) {
    		t.Error("huge must be ErrRange")
    	}
    	cases := []struct {
    		n    int64
    		iec  bool
    		want string
    	}{
    		{0, false, "0 B"}, {999, false, "999 B"}, {1000, false, "1 kB"}, {1023, true, "1023 B"}, {1024, true, "1 KiB"},
    		{1536, true, "1.5 KiB"}, {1500, false, "1.5 kB"}, {1234567, false, "1.23 MB"}, {1235000, false, "1.24 MB"},
    		{1048575, true, "1 MiB"}, {1048064, true, "1023.5 KiB"}, {999999, false, "1 MB"}, {999994, false, "999.99 kB"},
    		{-1536, true, "-1.5 KiB"}, {-5, false, "-5 B"}, {math.MaxInt64, false, "9.22 EB"}, {math.MaxInt64, true, "8 EiB"},
    		{math.MinInt64, true, "-8 EiB"}, {math.MinInt64, false, "-9.22 EB"}, {1 << 40, true, "1 TiB"}, {1010, false, "1.01 kB"},
    		{1001, false, "1 kB"}, {1005, false, "1.01 kB"},
    	}
    	for _, c := range cases {
    		if got := Format(c.n, c.iec); got != c.want {
    			t.Errorf("Format(%d, %v) = %q, want %q", c.n, c.iec, got, c.want)
    		}
    	}
    	for _, n := range []int64{0, 1, 1023, 1024, 1 << 20, 5 << 30, 1 << 62, 3 << 40} {
    		if back, err := Parse(Format(n, true)); err != nil || back != n {
    			t.Errorf("round trip %d -> %q -> %d, %v", n, Format(n, true), back, err)
    		}
    	}
    	_ = fmt.Sprint()
    }
'''))

# ------------------------------------------------------------------------------------------------- 3 scc
_SCC_STUB = d('''
    package scc

    // Graph is a directed graph over nodes 0..N-1.
    type Graph struct {
    	N   int
    	Adj [][]int
    }

    // Components returns the strongly connected components (see SPEC.md).
    func Components(g Graph) [][]int {
    	return nil
    }

    // Condense returns the DAG between components: edges[i] lists the components reachable by one edge from component i.
    func Condense(g Graph, comps [][]int) [][]int {
    	return nil
    }
''')
_SCC_FIX = d('''
    package scc

    import (
    	"container/heap"
    	"sort"
    )

    // Graph is a directed graph over nodes 0..N-1.
    type Graph struct {
    	N   int
    	Adj [][]int
    }

    type intHeap [][2]int // (min node, component index)

    func (h intHeap) Len() int            { return len(h) }
    func (h intHeap) Less(i, j int) bool  { return h[i][0] < h[j][0] }
    func (h intHeap) Swap(i, j int)       { h[i], h[j] = h[j], h[i] }
    func (h *intHeap) Push(x any)         { *h = append(*h, x.([2]int)) }
    func (h *intHeap) Pop() any           { o := *h; x := o[len(o)-1]; *h = o[:len(o)-1]; return x }

    func tarjan(g Graph) [][]int {
    	index := make([]int, g.N)
    	low := make([]int, g.N)
    	on := make([]bool, g.N)
    	for i := range index {
    		index[i] = -1
    	}
    	var comps [][]int
    	var st []int
    	next := 0
    	type frame struct{ v, ei int }
    	for s := 0; s < g.N; s++ {
    		if index[s] != -1 {
    			continue
    		}
    		call := []frame{{s, 0}}
    		index[s], low[s] = next, next
    		next++
    		st = append(st, s)
    		on[s] = true
    		for len(call) > 0 {
    			f := &call[len(call)-1]
    			v := f.v
    			if f.ei < len(g.Adj[v]) {
    				w := g.Adj[v][f.ei]
    				f.ei++
    				if index[w] == -1 {
    					index[w], low[w] = next, next
    					next++
    					st = append(st, w)
    					on[w] = true
    					call = append(call, frame{w, 0})
    				} else if on[w] && index[w] < low[v] {
    					low[v] = index[w]
    				}
    				continue
    			}
    			if low[v] == index[v] {
    				var c []int
    				for {
    					w := st[len(st)-1]
    					st = st[:len(st)-1]
    					on[w] = false
    					c = append(c, w)
    					if w == v {
    						break
    					}
    				}
    				sort.Ints(c)
    				comps = append(comps, c)
    			}
    			call = call[:len(call)-1]
    			if len(call) > 0 {
    				p := call[len(call)-1].v
    				if low[v] < low[p] {
    					low[p] = low[v]
    				}
    			}
    		}
    	}
    	return comps
    }

    // Components returns the strongly connected components (see SPEC.md).
    func Components(g Graph) [][]int {
    	raw := tarjan(g)
    	comp := make([]int, g.N)
    	for i, c := range raw {
    		for _, v := range c {
    			comp[v] = i
    		}
    	}
    	indeg := make([]int, len(raw))
    	out := make([]map[int]bool, len(raw))
    	for i := range out {
    		out[i] = map[int]bool{}
    	}
    	for v := 0; v < g.N; v++ {
    		for _, w := range g.Adj[v] {
    			a, b := comp[v], comp[w]
    			if a != b && !out[a][b] {
    				out[a][b] = true
    				indeg[b]++
    			}
    		}
    	}
    	h := &intHeap{}
    	for i, c := range raw {
    		if indeg[i] == 0 {
    			heap.Push(h, [2]int{c[0], i})
    		}
    	}
    	var res [][]int
    	for h.Len() > 0 {
    		x := heap.Pop(h).([2]int)
    		res = append(res, raw[x[1]])
    		for b := range out[x[1]] {
    			indeg[b]--
    			if indeg[b] == 0 {
    				heap.Push(h, [2]int{raw[b][0], b})
    			}
    		}
    	}
    	return res
    }

    // Condense returns the DAG between components: edges[i] lists the components reachable by one edge from component i.
    func Condense(g Graph, comps [][]int) [][]int {
    	comp := make([]int, g.N)
    	for i, c := range comps {
    		for _, v := range c {
    			comp[v] = i
    		}
    	}
    	edges := make([][]int, len(comps))
    	seen := make([]map[int]bool, len(comps))
    	for i := range seen {
    		seen[i] = map[int]bool{}
    	}
    	for v := 0; v < g.N; v++ {
    		for _, w := range g.Adj[v] {
    			a, b := comp[v], comp[w]
    			if a != b && !seen[a][b] {
    				seen[a][b] = true
    				edges[a] = append(edges[a], b)
    			}
    		}
    	}
    	for i := range edges {
    		sort.Ints(edges[i])
    		if edges[i] == nil {
    			edges[i] = []int{}
    		}
    	}
    	return edges
    }
''')
TASKS.append(_t("strong-components", "implement", "scc", '''
    # scc: strongly connected components and condensation

    Implement `Components` and `Condense` in `scc.go`.

    - `Components(g)` returns every strongly connected component of the directed graph `g` (nodes `0..N-1`;
      `Adj[v]` may contain duplicates and self-loops). Each component lists its nodes in ascending order. The
      components are ordered topologically (if any edge goes from component A to component B, A comes first);
      among components that could come next, pick the one whose smallest node is smallest.
    - `Condense(g, comps)` takes that list and returns `edges` where `edges[i]` is the ascending, duplicate-free
      list of component indices reachable from component `i` by a single edge (never `i` itself); use an empty,
      non-nil slice for none.
    - Graphs in tests have up to 200,000 nodes in a single long path: the implementation must not recurse once per
      node (keep an explicit stack), and must run in O(N + E log N) or better.
''', {"scc.go": _SCC_STUB}, {"scc.go": _SCC_FIX}, '''
    import "testing"

    func TestSmoke(t *testing.T) {
    	g := Graph{N: 2, Adj: [][]int{{1}, {0}}}
    	if c := Components(g); len(c) != 1 || len(c[0]) != 2 {
    		t.Fatal(c)
    	}
    }
''', '''
    import (
    	"fmt"
    	"math/rand"
    	"reflect"
    	"testing"
    )

    func reach(g Graph) [][]bool {
    	r := make([][]bool, g.N)
    	for s := 0; s < g.N; s++ {
    		r[s] = make([]bool, g.N)
    		st := []int{s}
    		r[s][s] = true
    		for len(st) > 0 {
    			v := st[len(st)-1]
    			st = st[:len(st)-1]
    			for _, w := range g.Adj[v] {
    				if !r[s][w] {
    					r[s][w] = true
    					st = append(st, w)
    				}
    			}
    		}
    	}
    	return r
    }

    func TestHidden(t *testing.T) {
    	g := Graph{N: 8, Adj: [][]int{{1}, {2, 4}, {0, 3}, {5}, {5, 4}, {3}, {7, 6}, {6, 5}}}
    	comps := Components(g)
    	want := [][]int{{0, 1, 2}, {4}, {6, 7}, {3, 5}}
    	if !reflect.DeepEqual(comps, want) {
    		t.Fatalf("Components = %v, want %v", comps, want)
    	}
    	if e := Condense(g, comps); !reflect.DeepEqual(e, [][]int{{1, 3}, {3}, {3}, {}}) {
    		t.Fatalf("Condense = %v", e)
    	}
    	if c := Components(Graph{N: 0, Adj: [][]int{}}); len(c) != 0 {
    		t.Fatal("empty graph")
    	}
    	iso := Graph{N: 4, Adj: [][]int{{}, {}, {}, {}}}
    	if c := Components(iso); !reflect.DeepEqual(c, [][]int{{0}, {1}, {2}, {3}}) {
    		t.Fatal("isolated", c)
    	}
    	tie := Graph{N: 5, Adj: [][]int{{}, {}, {0}, {1}, {2, 3, 3}}}
    	if c := Components(tie); !reflect.DeepEqual(c, [][]int{{4}, {2}, {0}, {3}, {1}}) {
    		t.Fatal("tie-break", c)
    	}
    	if e := Condense(tie, Components(tie)); !reflect.DeepEqual(e, [][]int{{1, 3}, {2}, {}, {4}, {}}) {
    		t.Fatal("condense tie", e)
    	}
    	rng := rand.New(rand.NewSource(4))
    	for trial := 0; trial < 150; trial++ {
    		n := 1 + rng.Intn(25)
    		gg := Graph{N: n, Adj: make([][]int, n)}
    		for v := 0; v < n; v++ {
    			for k := rng.Intn(4); k > 0; k-- {
    				gg.Adj[v] = append(gg.Adj[v], rng.Intn(n))
    			}
    		}
    		cs := Components(gg)
    		r := reach(gg)
    		pos := make([]int, n)
    		seen := 0
    		for i, c := range cs {
    			for k, v := range c {
    				pos[v] = i
    				seen++
    				if k > 0 && c[k-1] >= v {
    					t.Fatal("component not sorted", c)
    				}
    			}
    		}
    		if seen != n {
    			t.Fatal("not a partition")
    		}
    		for a := 0; a < n; a++ {
    			for b := 0; b < n; b++ {
    				same := r[a][b] && r[b][a]
    				if same != (pos[a] == pos[b]) {
    					t.Fatalf("trial %d: %d,%d wrongly grouped", trial, a, b)
    				}
    				if r[a][b] && pos[a] > pos[b] {
    					t.Fatalf("trial %d: not topological", trial)
    				}
    			}
    		}
    		for i, es := range Condense(gg, cs) {
    			for k, j := range es {
    				if j == i || (k > 0 && es[k-1] >= j) || j <= i {
    					t.Fatal("bad condensation edges", es)
    				}
    			}
    		}
    	}
    	big := Graph{N: 200000, Adj: make([][]int, 200000)}
    	for v := 0; v+1 < big.N; v++ {
    		big.Adj[v] = []int{v + 1}
    	}
    	big.Adj[big.N-1] = []int{100000}
    	cs := Components(big)
    	if len(cs) != 100001 || len(cs[len(cs)-1]) != 100000 || cs[0][0] != 0 {
    		t.Fatal("big chain", len(cs))
    	}
    	_ = fmt.Sprint()
    }
'''))

# ------------------------------------------------------------------------------------------------- 4 wal kv
_KV_BUG = d('''
    package walkv

    import (
    	"encoding/binary"
    	"hash/crc32"
    	"io"
    	"os"
    )

    // Store is a string key-value store persisted as an append-only log.
    // Record: [u32 payload length][u32 CRC-32 (IEEE) of payload][payload]; payload: op byte ('P' or 'D'),
    // u32 key length, key, then for 'P' the value bytes.
    type Store struct {
    	f    *os.File
    	data map[string]string
    }

    func Open(path string) (*Store, error) {
    	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0o644)
    	if err != nil {
    		return nil, err
    	}
    	s := &Store{f: f, data: map[string]string{}}
    	for {
    		var hdr [8]byte
    		if _, err := io.ReadFull(f, hdr[:]); err != nil {
    			break
    		}
    		n := binary.LittleEndian.Uint32(hdr[:4])
    		p := make([]byte, n)
    		if _, err := io.ReadFull(f, p); err != nil {
    			break
    		}
    		s.apply(p)
    	}
    	return s, nil
    }

    func (s *Store) apply(p []byte) {
    	kl := binary.LittleEndian.Uint32(p[1:5])
    	k := string(p[5 : 5+kl])
    	if p[0] == 'P' {
    		s.data[k] = string(p[5+kl:])
    	} else {
    		delete(s.data, k)
    	}
    }

    func (s *Store) write(p []byte) error {
    	var hdr [8]byte
    	binary.LittleEndian.PutUint32(hdr[:4], uint32(len(p)))
    	binary.LittleEndian.PutUint32(hdr[4:], crc32.ChecksumIEEE(p))
    	_, err := s.f.Write(append(hdr[:], p...))
    	return err
    }

    func record(op byte, k, v string) []byte {
    	p := []byte{op, 0, 0, 0, 0}
    	binary.LittleEndian.PutUint32(p[1:5], uint32(len(k)))
    	return append(append(p, k...), v...)
    }

    func (s *Store) Put(k, v string) error {
    	s.data[k] = v
    	return s.write(record('P', k, v))
    }

    func (s *Store) Delete(k string) error {
    	delete(s.data, k)
    	return s.write(record('D', k, ""))
    }

    func (s *Store) Get(k string) (string, bool) {
    	v, ok := s.data[k]
    	return v, ok
    }

    func (s *Store) Close() error { return s.f.Close() }
''')
_KV_FIX = d('''
    package walkv

    import (
    	"encoding/binary"
    	"errors"
    	"hash/crc32"
    	"io"
    	"os"
    	"sort"
    )

    // ErrCorrupt reports damage that is not a torn final record.
    var ErrCorrupt = errors.New("walkv: corrupt log")

    const maxRecord = 64 << 20

    // Store is a string key-value store persisted as an append-only log.
    // Record: [u32 payload length][u32 CRC-32 (IEEE) of payload][payload]; payload: op byte ('P' or 'D'),
    // u32 key length, key, then for 'P' the value bytes.
    type Store struct {
    	path string
    	f    *os.File
    	data map[string]string
    }

    func Open(path string) (*Store, error) {
    	raw, err := os.ReadFile(path)
    	if err != nil && !errors.Is(err, os.ErrNotExist) {
    		return nil, err
    	}
    	s := &Store{path: path, data: map[string]string{}}
    	good := 0
    	for off := 0; off < len(raw); {
    		if len(raw)-off < 8 {
    			break // torn header at the tail
    		}
    		n := int(binary.LittleEndian.Uint32(raw[off : off+4]))
    		sum := binary.LittleEndian.Uint32(raw[off+4 : off+8])
    		if n > maxRecord {
    			return nil, ErrCorrupt // a torn write never produces a complete header with a bogus length
    		}
    		if off+8+n > len(raw) {
    			break // torn payload at the tail
    		}
    		p := raw[off+8 : off+8+n]
    		if crc32.ChecksumIEEE(p) != sum || !valid(p) {
    			if off+8+n == len(raw) {
    				break // a damaged final record is a torn write
    			}
    			return nil, ErrCorrupt
    		}
    		s.apply(p)
    		off += 8 + n
    		good = off
    	}
    	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0o644)
    	if err != nil {
    		return nil, err
    	}
    	if err := f.Truncate(int64(good)); err != nil {
    		f.Close()
    		return nil, err
    	}
    	if _, err := f.Seek(int64(good), io.SeekStart); err != nil {
    		f.Close()
    		return nil, err
    	}
    	s.f = f
    	return s, nil
    }

    func valid(p []byte) bool {
    	if len(p) < 5 || (p[0] != 'P' && p[0] != 'D') {
    		return false
    	}
    	kl := int(binary.LittleEndian.Uint32(p[1:5]))
    	if kl > len(p)-5 {
    		return false
    	}
    	return p[0] == 'P' || kl == len(p)-5
    }

    func (s *Store) apply(p []byte) {
    	kl := binary.LittleEndian.Uint32(p[1:5])
    	k := string(p[5 : 5+kl])
    	if p[0] == 'P' {
    		s.data[k] = string(p[5+kl:])
    	} else {
    		delete(s.data, k)
    	}
    }

    func frame(p []byte) []byte {
    	var hdr [8]byte
    	binary.LittleEndian.PutUint32(hdr[:4], uint32(len(p)))
    	binary.LittleEndian.PutUint32(hdr[4:], crc32.ChecksumIEEE(p))
    	return append(hdr[:], p...)
    }

    func (s *Store) write(p []byte) error {
    	if _, err := s.f.Write(frame(p)); err != nil {
    		return err
    	}
    	return s.f.Sync()
    }

    func record(op byte, k, v string) []byte {
    	p := []byte{op, 0, 0, 0, 0}
    	binary.LittleEndian.PutUint32(p[1:5], uint32(len(k)))
    	return append(append(p, k...), v...)
    }

    func (s *Store) Put(k, v string) error {
    	if err := s.write(record('P', k, v)); err != nil {
    		return err
    	}
    	s.data[k] = v
    	return nil
    }

    func (s *Store) Delete(k string) error {
    	if _, ok := s.data[k]; !ok {
    		return nil
    	}
    	if err := s.write(record('D', k, "")); err != nil {
    		return err
    	}
    	delete(s.data, k)
    	return nil
    }

    func (s *Store) Get(k string) (string, bool) {
    	v, ok := s.data[k]
    	return v, ok
    }

    func (s *Store) Len() int { return len(s.data) }

    // Compact rewrites the log with one Put per live key (sorted by key) and atomically replaces it.
    func (s *Store) Compact() error {
    	keys := make([]string, 0, len(s.data))
    	for k := range s.data {
    		keys = append(keys, k)
    	}
    	sort.Strings(keys)
    	var buf []byte
    	for _, k := range keys {
    		buf = append(buf, frame(record('P', k, s.data[k]))...)
    	}
    	tmp := s.path + ".compact"
    	if err := os.WriteFile(tmp, buf, 0o644); err != nil {
    		return err
    	}
    	if err := os.Rename(tmp, s.path); err != nil {
    		return err
    	}
    	f, err := os.OpenFile(s.path, os.O_RDWR, 0o644)
    	if err != nil {
    		return err
    	}
    	if _, err := f.Seek(0, io.SeekEnd); err != nil {
    		f.Close()
    		return err
    	}
    	old := s.f
    	s.f = f
    	return old.Close()
    }

    func (s *Store) Close() error { return s.f.Close() }
''')
TASKS.append(_t("wal-kv", "multi-bug-extend", "walkv", '''
    # walkv: crash-safe log replay and compaction

    `walkv.go` persists a key-value map as an append-only log (record format in the file comment). After a crash,
    replay must be correct and must not silently drop data. Required:

    - `Open(path)` creates the file if missing and replays every record. A torn tail (a final header shorter than
      8 bytes, a final payload shorter than its length, or a final record whose CRC or structure is invalid) is
      discarded and the file is TRUNCATED to the end of the last good record, so later appends are readable.
      Damage followed by more data (a bad CRC/structure in a record that is not the last one) means real
      corruption: return `ErrCorrupt` (exported) and do not modify the file. A payload is structurally valid when
      its op is `P` or `D`, its key length fits, and a `D` record has no value bytes. A declared length above 64 MiB
      anywhere (even in the final header) is also `ErrCorrupt`.
    - `Put`/`Delete` update memory only after the record was written and `fsync`ed; `Delete` of a missing key writes
      nothing. New: `Len()`.
    - New: `Compact()` rewrites the log as one `P` record per live key, in ascending key order, written to a
      temporary file in the same directory and renamed over the log; the store stays usable afterwards.
''', {"walkv.go": _KV_BUG}, {"walkv.go": _KV_FIX}, '''
    import (
    	"path/filepath"
    	"testing"
    )

    func TestSmoke(t *testing.T) {
    	p := filepath.Join(t.TempDir(), "db.log")
    	s, err := Open(p)
    	if err != nil {
    		t.Fatal(err)
    	}
    	s.Put("a", "1")
    	s.Close()
    	s, _ = Open(p)
    	if v, ok := s.Get("a"); !ok || v != "1" {
    		t.Fatal(v)
    	}
    }
''', '''
    import (
    	"bytes"
    	"encoding/binary"
    	"errors"
    	"fmt"
    	"hash/crc32"
    	"os"
    	"path/filepath"
    	"testing"
    )

    func rec(op byte, k, v string) []byte {
    	p := []byte{op, 0, 0, 0, 0}
    	binary.LittleEndian.PutUint32(p[1:5], uint32(len(k)))
    	p = append(append(p, k...), v...)
    	var h [8]byte
    	binary.LittleEndian.PutUint32(h[:4], uint32(len(p)))
    	binary.LittleEndian.PutUint32(h[4:], crc32.ChecksumIEEE(p))
    	return append(h[:], p...)
    }

    func mustOpen(t *testing.T, p string) *Store {
    	s, err := Open(p)
    	if err != nil {
    		t.Fatal(err)
    	}
    	return s
    }

    func TestHidden(t *testing.T) {
    	dir := t.TempDir()
    	p := filepath.Join(dir, "db.log")
    	s := mustOpen(t, p)
    	for i := 0; i < 50; i++ {
    		if err := s.Put(fmt.Sprintf("k%02d", i), fmt.Sprint(i)); err != nil {
    			t.Fatal(err)
    		}
    	}
    	s.Delete("k07")
    	s.Put("k08", "")
    	st0, _ := os.Stat(p)
    	s.Delete("missing")
    	st1, _ := os.Stat(p)
    	if st0.Size() != st1.Size() {
    		t.Fatal("deleting a missing key must not write")
    	}
    	s.Close()
    	good, _ := os.ReadFile(p)
    	for _, tail := range [][]byte{{1, 2, 3}, rec('P', "zz", "torn")[:12], func() []byte { r := rec('P', "zz", "bad"); r[len(r)-1] ^= 1; return r }(),
    		rec('X', "zz", "v"), rec('D', "k01", "extra")} {
    		os.WriteFile(p, append(append([]byte{}, good...), tail...), 0o644)
    		s := mustOpen(t, p)
    		if s.Len() != 49 {
    			t.Fatalf("Len = %d", s.Len())
    		}
    		if _, ok := s.Get("zz"); ok {
    			t.Fatal("torn record applied")
    		}
    		if v, ok := s.Get("k08"); !ok || v != "" {
    			t.Fatal("empty value lost")
    		}
    		if _, ok := s.Get("k07"); ok {
    			t.Fatal("delete lost")
    		}
    		if fi, _ := os.Stat(p); fi.Size() != int64(len(good)) {
    			t.Fatalf("torn tail not truncated: %d vs %d", fi.Size(), len(good))
    		}
    		s.Put("after", "crash")
    		s.Close()
    		s = mustOpen(t, p)
    		if v, ok := s.Get("after"); !ok || v != "crash" {
    			t.Fatal("append after recovery unreadable")
    		}
    		s.Close()
    		os.WriteFile(p, good, 0o644)
    	}
    	mid := append([]byte{}, good...)
    	mid[30] ^= 0xff // inside the second record's payload
    	os.WriteFile(p, mid, 0o644)
    	if _, err := Open(p); !errors.Is(err, ErrCorrupt) {
    		t.Fatalf("mid-log damage: %v", err)
    	}
    	if after, _ := os.ReadFile(p); !bytes.Equal(after, mid) {
    		t.Fatal("corrupt log was modified")
    	}
    	huge := append(append([]byte{}, good[:len(rec('P', "k00", "0"))]...), 0xff, 0xff, 0xff, 0x7f, 0, 0, 0, 0)
    	huge = append(huge, good[len(rec('P', "k00", "0")):]...)
    	os.WriteFile(p, huge, 0o644)
    	if _, err := Open(p); !errors.Is(err, ErrCorrupt) {
    		t.Fatal("oversized mid record must be ErrCorrupt", err)
    	}
    	os.WriteFile(p, good, 0o644)
    	s = mustOpen(t, p)
    	if err := s.Compact(); err != nil {
    		t.Fatal(err)
    	}
    	var want []byte
    	for i := 0; i < 50; i++ {
    		if i == 7 {
    			continue
    		}
    		v := fmt.Sprint(i)
    		if i == 8 {
    			v = ""
    		}
    		want = append(want, rec('P', fmt.Sprintf("k%02d", i), v)...)
    	}
    	if got, _ := os.ReadFile(p); !bytes.Equal(got, want) {
    		t.Fatal("compacted log differs")
    	}
    	s.Put("new", "x")
    	s.Delete("k00")
    	s.Close()
    	s = mustOpen(t, p)
    	if v, _ := s.Get("new"); v != "x" || s.Len() != 49 {
    		t.Fatal("store unusable after compaction")
    	}
    	s.Close()
    	if ents, _ := os.ReadDir(dir); len(ents) != 1 {
    		t.Fatal("compaction left temp files", len(ents))
    	}
    	q := filepath.Join(dir, "sub")
    	os.Mkdir(q, 0o755)
    	e := mustOpen(t, filepath.Join(q, "new.log"))
    	if e.Len() != 0 {
    		t.Fatal("new store")
    	}
    	e.Close()
    }
'''))

# ------------------------------------------------------------------------------------------------- 5 channel merge
_MG_STUB = d('''
    package merge

    import "context"

    // Merge merges ascending input channels into one ascending output channel (see SPEC.md).
    func Merge(ctx context.Context, ins ...<-chan int) <-chan int {
    	out := make(chan int)
    	close(out)
    	return out
    }
''')
_MG_FIX = d('''
    package merge

    import (
    	"container/heap"
    	"context"
    )

    type item struct{ v, src int }
    type pq []item

    func (h pq) Len() int { return len(h) }
    func (h pq) Less(i, j int) bool {
    	if h[i].v != h[j].v {
    		return h[i].v < h[j].v
    	}
    	return h[i].src < h[j].src
    }
    func (h pq) Swap(i, j int)  { h[i], h[j] = h[j], h[i] }
    func (h *pq) Push(x any)    { *h = append(*h, x.(item)) }
    func (h *pq) Pop() any      { o := *h; x := o[len(o)-1]; *h = o[:len(o)-1]; return x }

    // Merge merges ascending input channels into one ascending output channel (see SPEC.md).
    func Merge(ctx context.Context, ins ...<-chan int) <-chan int {
    	out := make(chan int)
    	go func() {
    		defer close(out)
    		h := &pq{}
    		recv := func(i int) bool {
    			select {
    			case v, ok := <-ins[i]:
    				if ok {
    					heap.Push(h, item{v, i})
    				}
    				return true
    			case <-ctx.Done():
    				return false
    			}
    		}
    		for i := range ins {
    			if !recv(i) {
    				return
    			}
    		}
    		last, have := 0, false
    		for h.Len() > 0 {
    			it := heap.Pop(h).(item)
    			if !have || it.v != last {
    				select {
    				case out <- it.v:
    				case <-ctx.Done():
    					return
    				}
    				last, have = it.v, true
    			}
    			if !recv(it.src) {
    				return
    			}
    		}
    	}()
    	return out
    }
''')
TASKS.append(_t("channel-merge", "implement", "merge", '''
    # merge: k-way merge of sorted channels

    Implement `Merge(ctx, ins...)` in `merge.go`. Each input channel delivers non-decreasing ints and is
    eventually closed by its producer. `Merge` returns immediately with an output channel that delivers the
    sorted union of all inputs WITHOUT duplicates (each distinct value once), then is closed once every input is
    closed and drained.

    - It must be lazy: hold at most one pending value per input (never read an input ahead of what is needed to
      decide the next output), so infinite inputs work.
    - If `ctx` is cancelled, the output channel is closed promptly (even if nobody is reading it or an input
      blocks) and no goroutine started by `Merge` remains. Do not close or drain the inputs.
    - With no inputs the output is closed immediately. Must be race-free.
''', {"merge.go": _MG_STUB}, {"merge.go": _MG_FIX}, '''
    import (
    	"context"
    	"testing"
    )

    func TestSmoke(t *testing.T) {
    	a, b := make(chan int, 2), make(chan int, 2)
    	a <- 1
    	a <- 3
    	b <- 2
    	close(a)
    	close(b)
    	var got []int
    	for v := range Merge(context.Background(), a, b) {
    		got = append(got, v)
    	}
    	if len(got) != 3 || got[0] != 1 || got[2] != 3 {
    		t.Fatal(got)
    	}
    }
''', '''
    import (
    	"context"
    	"fmt"
    	"reflect"
    	"runtime"
    	"sync/atomic"
    	"testing"
    	"time"
    )

    func src(vals ...int) <-chan int {
    	c := make(chan int)
    	go func() {
    		for _, v := range vals {
    			c <- v
    		}
    		close(c)
    	}()
    	return c
    }

    func collect(c <-chan int) []int {
    	var out []int
    	for v := range c {
    		out = append(out, v)
    	}
    	return out
    }

    func TestHidden(t *testing.T) {
    	base := runtime.NumGoroutine()
    	bg := context.Background()
    	if got := collect(Merge(bg)); got != nil {
    		t.Fatal("no inputs", got)
    	}
    	got := collect(Merge(bg, src(1, 1, 4, 9), src(), src(-3, 1, 2, 9, 9, 12), src(4)))
    	if !reflect.DeepEqual(got, []int{-3, 1, 2, 4, 9, 12}) {
    		t.Fatal(got)
    	}
    	// laziness: an infinite input is read only as far as needed
    	var reads int64
    	inf := make(chan int)
    	stop := make(chan struct{})
    	go func() {
    		defer close(inf)
    		for i := 0; ; i += 2 {
    			select {
    			case inf <- i:
    				atomic.AddInt64(&reads, 1)
    			case <-stop:
    				return
    			}
    		}
    	}()
    	ctx, cancel := context.WithCancel(bg)
    	out := Merge(ctx, inf, src(1, 3, 5))
    	var first []int
    	for i := 0; i < 6; i++ {
    		first = append(first, <-out)
    	}
    	if !reflect.DeepEqual(first, []int{0, 1, 2, 3, 4, 5}) {
    		t.Fatal(first)
    	}
    	time.Sleep(20 * time.Millisecond)
    	if r := atomic.LoadInt64(&reads); r > 5 {
    		t.Fatalf("read %d values ahead of the consumer", r)
    	}
    	cancel()
    	deadline := time.After(2 * time.Second)
    	for open := true; open; {
    		select {
    		case _, open = <-out:
    		case <-deadline:
    			t.Fatal("output not closed after cancel")
    		}
    	}
    	close(stop)
    	// cancellation while an input blocks forever and nobody reads
    	block := make(chan int)
    	ctx2, cancel2 := context.WithCancel(bg)
    	out2 := Merge(ctx2, block, src(7))
    	time.Sleep(10 * time.Millisecond)
    	cancel2()
    	select {
    	case _, ok := <-out2:
    		if ok {
    			t.Fatal("value after cancel with blocked input")
    		}
    	case <-time.After(2 * time.Second):
    		t.Fatal("blocked input prevented close")
    	}
    	ctx3, cancel3 := context.WithCancel(bg)
    	_ = Merge(ctx3, src(1, 2, 3), src(4))
    	time.Sleep(10 * time.Millisecond)
    	cancel3()
    	time.Sleep(100 * time.Millisecond)
    	if n := runtime.NumGoroutine(); n > base+3 {
    		t.Fatalf("goroutine leak: %d -> %d", base, n)
    	}
    	big := make([]<-chan int, 64)
    	want := []int{}
    	for i := range big {
    		vals := []int{}
    		for k := 0; k < 200; k++ {
    			vals = append(vals, k*64+i)
    		}
    		big[i] = src(vals...)
    	}
    	for k := 0; k < 200*64; k++ {
    		want = append(want, k)
    	}
    	if got := collect(Merge(bg, big...)); !reflect.DeepEqual(got, want) {
    		t.Fatal("64-way merge wrong")
    	}
    	_ = fmt.Sprint()
    }
'''))

# ------------------------------------------------------------------------------------------------- 6 gitignore
_GI_STUB = d('''
    package ignore

    import "strings"

    // Matcher decides whether paths are ignored by a list of .gitignore lines.
    type Matcher struct {
    	lines []string
    }

    func New(lines []string) *Matcher {
    	return &Matcher{lines: lines}
    }

    // Ignored reports whether the slash-separated relative path is ignored.
    func (m *Matcher) Ignored(path string, isDir bool) bool {
    	for _, l := range m.lines {
    		if strings.HasSuffix(path, l) {
    			return true
    		}
    	}
    	return false
    }
''')
_GI_FIX = d('''
    package ignore

    import "strings"

    type rule struct {
    	segs    []string
    	negate  bool
    	dirOnly bool
    	anchor  bool
    }

    // Matcher decides whether paths are ignored by a list of .gitignore lines.
    type Matcher struct {
    	rules []rule
    }

    func New(lines []string) *Matcher {
    	m := &Matcher{}
    	for _, raw := range lines {
    		l := strings.TrimRight(raw, "\\r")
    		// trailing spaces are ignored unless escaped
    		for strings.HasSuffix(l, " ") && !strings.HasSuffix(l, "\\\\ ") {
    			l = l[:len(l)-1]
    		}
    		if l == "" || strings.HasPrefix(l, "#") {
    			continue
    		}
    		r := rule{}
    		if strings.HasPrefix(l, "!") {
    			r.negate = true
    			l = l[1:]
    		} else if strings.HasPrefix(l, "\\\\!") || strings.HasPrefix(l, "\\\\#") {
    			l = l[1:]
    		}
    		if strings.HasSuffix(l, "/") {
    			r.dirOnly = true
    			l = strings.TrimRight(l, "/")
    		}
    		if l == "" {
    			continue
    		}
    		if strings.Contains(l, "/") {
    			r.anchor = true
    			l = strings.TrimPrefix(l, "/")
    		}
    		r.segs = strings.Split(l, "/")
    		m.rules = append(m.rules, r)
    	}
    	return m
    }

    // seg matches one path segment against one glob segment (*, ?, [...], \\ escapes; never '/').
    func seg(p, s string) bool {
    	if p == "" {
    		return s == ""
    	}
    	switch p[0] {
    	case '*':
    		for i := 0; i <= len(s); i++ {
    			if seg(p[1:], s[i:]) {
    				return true
    			}
    		}
    		return false
    	case '?':
    		return s != "" && seg(p[1:], s[1:])
    	case '[':
    		end := strings.IndexByte(p[1:], ']')
    		if end == 0 {
    			if e2 := strings.IndexByte(p[2:], ']'); e2 >= 0 {
    				end = e2 + 1
    			} else {
    				end = -1
    			}
    		}
    		if end < 0 {
    			return s != "" && s[0] == '[' && seg(p[1:], s[1:])
    		}
    		set := p[1 : end+1]
    		neg := strings.HasPrefix(set, "!") || strings.HasPrefix(set, "^")
    		if neg {
    			set = set[1:]
    		}
    		if s == "" {
    			return false
    		}
    		hit := false
    		for i := 0; i < len(set); i++ {
    			if i+2 < len(set) && set[i+1] == '-' {
    				if set[i] <= s[0] && s[0] <= set[i+2] {
    					hit = true
    				}
    				i += 2
    			} else if set[i] == s[0] {
    				hit = true
    			}
    		}
    		return hit != neg && seg(p[end+2:], s[1:])
    	case '\\\\':
    		if len(p) > 1 {
    			return s != "" && s[0] == p[1] && seg(p[2:], s[1:])
    		}
    		return s == "\\\\"
    	default:
    		return s != "" && s[0] == p[0] && seg(p[1:], s[1:])
    	}
    }

    func match(ps, ss []string) bool {
    	if len(ps) == 0 {
    		return len(ss) == 0
    	}
    	if ps[0] == "**" {
    		if len(ps) == 1 {
    			return len(ss) > 0 // a trailing "/**" matches everything inside, not the directory itself
    		}
    		for i := 0; i <= len(ss); i++ {
    			if match(ps[1:], ss[i:]) {
    				return true
    			}
    		}
    		return false
    	}
    	return len(ss) > 0 && seg(ps[0], ss[0]) && match(ps[1:], ss[1:])
    }

    func (m *Matcher) direct(segs []string, isDir bool) bool {
    	ignored := false
    	for _, r := range m.rules {
    		if r.dirOnly && !isDir {
    			continue
    		}
    		var ok bool
    		if r.anchor {
    			ok = match(r.segs, segs)
    		} else {
    			ok = seg(r.segs[0], segs[len(segs)-1])
    		}
    		if ok {
    			ignored = !r.negate
    		}
    	}
    	return ignored
    }

    // Ignored reports whether the slash-separated relative path is ignored.
    func (m *Matcher) Ignored(path string, isDir bool) bool {
    	segs := strings.Split(strings.Trim(path, "/"), "/")
    	for i := 1; i < len(segs); i++ {
    		if m.direct(segs[:i], true) {
    			return true
    		}
    	}
    	return m.direct(segs, isDir)
    }
''')
TASKS.append(_t("gitignore-match", "implement", "ignore", '''
    # ignore: implement .gitignore matching

    Implement `New(lines)` and `(*Matcher).Ignored(path, isDir)` in `ignore.go` with git's semantics for a single
    `.gitignore` at the repository root. Paths are slash-separated and relative to the root (`src/app/main.go`).

    - Blank lines and lines starting with `#` are skipped; `\\#` and `\\!` at the start escape those characters.
      Trailing spaces are removed unless escaped with `\\`. A trailing `\\r` is removed.
    - A leading `!` negates the pattern (re-includes). The LAST matching pattern decides.
    - A trailing `/` makes the pattern match directories only.
    - A pattern containing a `/` (other than a trailing one) is anchored to the root (a leading `/` is dropped) and
      matched segment by segment against the whole path; otherwise it matches the last segment (the name) at any
      depth.
    - Globs: `*` (any run within a segment), `?` (one char), `[abc]`, `[a-z]`, `[!a]` / `[^a]` (a `]` right after
      `[` or `[!` is a literal member; an unclosed `[` is a literal `[`), `\\x` (literal x). In anchored patterns a
      segment that is exactly `**` matches zero or more segments (`**/x`, `a/**/b`); a trailing `/**` matches
      everything inside the directory but not the directory itself.
    - If any parent directory of a path is ignored, the path is ignored, and a negation can NOT re-include it
      (git does not descend into ignored directories). `Ignored` checks the parents itself, using `isDir=true` for
      them.
''', {"ignore.go": _GI_STUB}, {"ignore.go": _GI_FIX}, '''
    import "testing"

    func TestSmoke(t *testing.T) {
    	m := New([]string{"*.log"})
    	if !m.Ignored("debug.log", false) || m.Ignored("main.go", false) {
    		t.Fatal("basic glob")
    	}
    }
''', '''
    import (
    	"fmt"
    	"testing"
    )

    func TestHidden(t *testing.T) {
    	m := New([]string{
    		"# comment", "", "*.log", "!keep.log", "build/", "/root.txt", "docs/*.md", "!docs/README.md", "**/tmp", "cache/**",
    		"a/**/z", "\\\\#hash", "\\\\!bang", "trail\\\\ ", "space   ", "[Tt]humbs.db", "?.o", "x[!0-9]y", "lit[", "node_modules",
    		"!node_modules/keep", "out/", "!out/keep.txt", "vendor/**/*.tmp", "c\\\\*d", "w/\\r",
    	})
    	cases := []struct {
    		p   string
    		dir bool
    		w   bool
    	}{
    		{"app.log", false, true}, {"deep/a/b.log", false, true}, {"keep.log", false, false}, {"x/keep.log", false, false},
    		{"build", true, true}, {"build", false, false}, {"src/build", true, true}, {"build/x.c", false, true},
    		{"root.txt", false, true}, {"sub/root.txt", false, false}, {"docs/a.md", false, true}, {"docs/README.md", false, false},
    		{"docs/sub/a.md", false, false}, {"tmp", true, true}, {"a/b/tmp", false, true}, {"a/b/tmp/f", false, true},
    		{"cache/x/y", false, true}, {"cache", true, false}, {"a/z", false, true}, {"a/b/c/z", false, true}, {"b/a/z", false, false},
    		{"#hash", false, true}, {"!bang", false, true}, {"trail ", false, true}, {"trail", false, false}, {"space", false, true},
    		{"Thumbs.db", false, true}, {"thumbs.db", false, true}, {"Xhumbs.db", false, false}, {"a.o", false, true}, {"ab.o", false, false},
    		{"xay", false, true}, {"x5y", false, false}, {"lit[", false, true}, {"node_modules/keep", false, true},
    		{"node_modules", true, true}, {"out/keep.txt", false, true}, {"out/other", false, true}, {"vendor/a/b.tmp", false, true},
    		{"vendor/b.tmp", false, true}, {"b.tmp", false, false}, {"c*d", false, true}, {"cxd", false, false}, {"w", true, true},
    		{"comment", false, false}, {"main.go", false, false}, {"/app.log", false, true}, {"docs", true, false},
    	}
    	for _, c := range cases {
    		if got := m.Ignored(c.p, c.dir); got != c.w {
    			t.Errorf("Ignored(%q, dir=%v) = %v, want %v", c.p, c.dir, got, c.w)
    		}
    	}
    	n := New([]string{"*", "!*/", "!*.go", "vendor/"})
    	for _, c := range []struct {
    		p string
    		w bool
    	}{{"main.go", false}, {"README", true}, {"pkg/x.go", false}, {"pkg/x.txt", true}, {"vendor/x.go", true}} {
    		if got := n.Ignored(c.p, false); got != c.w {
    			t.Errorf("whitelist %q = %v", c.p, got)
    		}
    	}
    	_ = fmt.Sprint()
    }
'''))

# ------------------------------------------------------------------------------------------------- 7 mqtt topics
_MQ_STUB = d('''
    package topics

    import "errors"

    var ErrFilter = errors.New("topics: invalid filter")
    var ErrTopic = errors.New("topics: invalid topic")

    // Broker routes published topics to subscriptions with MQTT wildcard filters.
    type Broker struct{}

    func NewBroker() *Broker { return &Broker{} }

    // Subscribe registers a filter; it returns the subscription id and the retained topics it matches (sorted).
    func (b *Broker) Subscribe(filter string) (int, []string, error) { return 0, nil, ErrFilter }

    func (b *Broker) Unsubscribe(id int) bool { return false }

    // Publish returns the ids of matching subscriptions in ascending order.
    func (b *Broker) Publish(topic string, payload []byte, retain bool) ([]int, error) { return nil, ErrTopic }
''')
_MQ_FIX = d('''
    package topics

    import (
    	"errors"
    	"sort"
    	"strings"
    	"sync"
    	"unicode/utf8"
    )

    var ErrFilter = errors.New("topics: invalid filter")
    var ErrTopic = errors.New("topics: invalid topic")

    // Broker routes published topics to subscriptions with MQTT wildcard filters.
    type Broker struct {
    	mu       sync.Mutex
    	next     int
    	subs     map[int][]string
    	retained map[string][]byte
    }

    func NewBroker() *Broker { return &Broker{next: 1, subs: map[int][]string{}, retained: map[string][]byte{}} }

    func validFilter(f string) bool {
    	if f == "" || !utf8.ValidString(f) || strings.ContainsRune(f, 0) {
    		return false
    	}
    	levels := strings.Split(f, "/")
    	for i, l := range levels {
    		if l == "#" {
    			if i != len(levels)-1 {
    				return false
    			}
    		} else if l == "+" {
    			continue
    		} else if strings.ContainsAny(l, "+#") {
    			return false
    		}
    	}
    	return true
    }

    func validTopic(t string) bool {
    	return t != "" && utf8.ValidString(t) && !strings.ContainsAny(t, "+#\\x00")
    }

    func matches(filter []string, topic string) bool {
    	tl := strings.Split(topic, "/")
    	if strings.HasPrefix(topic, "$") && (filter[0] == "+" || filter[0] == "#") {
    		return false
    	}
    	for i, f := range filter {
    		if f == "#" {
    			return true
    		}
    		if i >= len(tl) {
    			return false
    		}
    		if f != "+" && f != tl[i] {
    			return false
    		}
    	}
    	return len(filter) == len(tl)
    }

    // Subscribe registers a filter; it returns the subscription id and the retained topics it matches (sorted).
    func (b *Broker) Subscribe(filter string) (int, []string, error) {
    	if !validFilter(filter) {
    		return 0, nil, ErrFilter
    	}
    	b.mu.Lock()
    	defer b.mu.Unlock()
    	id := b.next
    	b.next++
    	fl := strings.Split(filter, "/")
    	b.subs[id] = fl
    	ret := []string{}
    	for t := range b.retained {
    		if matches(fl, t) {
    			ret = append(ret, t)
    		}
    	}
    	sort.Strings(ret)
    	return id, ret, nil
    }

    func (b *Broker) Unsubscribe(id int) bool {
    	b.mu.Lock()
    	defer b.mu.Unlock()
    	if _, ok := b.subs[id]; !ok {
    		return false
    	}
    	delete(b.subs, id)
    	return true
    }

    // Publish returns the ids of matching subscriptions in ascending order.
    func (b *Broker) Publish(topic string, payload []byte, retain bool) ([]int, error) {
    	if !validTopic(topic) {
    		return nil, ErrTopic
    	}
    	b.mu.Lock()
    	defer b.mu.Unlock()
    	if retain {
    		if len(payload) == 0 {
    			delete(b.retained, topic)
    		} else {
    			b.retained[topic] = append([]byte(nil), payload...)
    		}
    	}
    	ids := []int{}
    	for id, f := range b.subs {
    		if matches(f, topic) {
    			ids = append(ids, id)
    		}
    	}
    	sort.Ints(ids)
    	return ids, nil
    }

    // Retained returns a copy of the retained payload for topic.
    func (b *Broker) Retained(topic string) ([]byte, bool) {
    	b.mu.Lock()
    	defer b.mu.Unlock()
    	p, ok := b.retained[topic]
    	return append([]byte(nil), p...), ok
    }
''')
TASKS.append(_t("mqtt-topics", "implement", "topics", '''
    # topics: MQTT topic filters and retained messages

    Implement the `Broker` in `topics.go` (MQTT 3.1.1 section 4.7 semantics).

    - Topics and filters are UTF-8 strings split into levels by `/` (empty levels are allowed: `a//b`, `/x`).
      Topics must be non-empty, valid UTF-8, and contain no `+`, `#` or NUL; else `ErrTopic`.
    - Filters: `+` matches exactly one level and must occupy a whole level; `#` matches the parent level and any
      number of child levels and must be the whole LAST level (`sport/#` matches `sport` and `sport/a/b`). Any
      other use of `+`/`#`, an empty filter, invalid UTF-8 or NUL is `ErrFilter`.
    - Topics starting with `$` are not matched by filters whose first level is `+` or `#`.
    - `Subscribe(filter)` returns a new id (1, 2, 3, ... never reused) and the sorted list of retained topics the
      filter matches (empty, non-nil slice if none). `Unsubscribe(id)` reports whether it existed.
    - `Publish(topic, payload, retain)` returns the ids of matching subscriptions in ascending order (empty,
      non-nil if none). With `retain`, the payload is stored for the topic (a copy), replacing the previous one;
      a retained publish with an empty payload deletes it. New: `Retained(topic)` returns a copy of the payload.
    - Safe for concurrent use.
''', {"topics.go": _MQ_STUB}, {"topics.go": _MQ_FIX}, '''
    import "testing"

    func TestSmoke(t *testing.T) {
    	b := NewBroker()
    	id, _, err := b.Subscribe("home/+/temp")
    	if err != nil {
    		t.Fatal(err)
    	}
    	got, _ := b.Publish("home/kitchen/temp", []byte("21"), false)
    	if len(got) != 1 || got[0] != id {
    		t.Fatal(got)
    	}
    }
''', '''
    import (
    	"errors"
    	"fmt"
    	"reflect"
    	"sort"
    	"sync"
    	"testing"
    )

    func TestHidden(t *testing.T) {
    	b := NewBroker()
    	sub := func(f string) int {
    		id, _, err := b.Subscribe(f)
    		if err != nil {
    			t.Fatalf("Subscribe(%q): %v", f, err)
    		}
    		return id
    	}
    	ids := map[string]int{}
    	for _, f := range []string{"sport/#", "sport/+", "sport/tennis/+", "+/+", "/+", "+", "#", "a//b", "$SYS/#", "+/monitor",
    		"sport/tennis/player1/#", "sport"} {
    		ids[f] = sub(f)
    	}
    	if ids["sport/#"] != 1 || ids["sport"] != 12 {
    		t.Fatal("ids must count from 1")
    	}
    	pub := func(topic string) []string {
    		got, err := b.Publish(topic, nil, false)
    		if err != nil {
    			t.Fatalf("Publish(%q): %v", topic, err)
    		}
    		var fs []string
    		for _, id := range got {
    			for f, i := range ids {
    				if i == id {
    					fs = append(fs, f)
    				}
    			}
    		}
    		return fs
    	}
    	expect := map[string][]string{
    		"sport":                        {"sport/#", "+", "#", "sport"},
    		"sport/tennis":                 {"sport/#", "sport/+", "+/+", "#"},
    		"sport/tennis/player1":         {"sport/#", "sport/tennis/+", "#", "sport/tennis/player1/#"},
    		"sport/tennis/player1/ranking": {"sport/#", "#", "sport/tennis/player1/#"},
    		"/finance":                     {"+/+", "/+", "#"},
    		"a//b":                         {"#", "a//b"},
    		"$SYS/monitor":                 {"$SYS/#"},
    		"$SYS":                         {"$SYS/#"},
    		"x/monitor":                    {"+/+", "#", "+/monitor"},
    		"sport/":                       {"sport/#", "sport/+", "+/+", "#"},
    	}
    	for topic, want := range expect {
    		got := pub(topic)
    		wantIDs, gotIDs := []int{}, []int{}
    		for _, f := range want {
    			wantIDs = append(wantIDs, ids[f])
    		}
    		for _, f := range got {
    			gotIDs = append(gotIDs, ids[f])
    		}
    		sort.Ints(wantIDs)
    		if !reflect.DeepEqual(gotIDs, wantIDs) {
    			t.Errorf("Publish(%q) matched %v, want %v", topic, got, want)
    		}
    	}
    	raw, _ := b.Publish("sport/tennis", nil, false)
    	for i := 1; i < len(raw); i++ {
    		if raw[i-1] >= raw[i] {
    			t.Fatal("ids not ascending", raw)
    		}
    	}
    	for _, bad := range []string{"", "sport/tennis#", "sport/#/x", "sp+rt", "+x/y", "a/#b", "\\xff", "a\\x00b", "##"} {
    		if _, _, err := b.Subscribe(bad); !errors.Is(err, ErrFilter) {
    			t.Errorf("Subscribe(%q) should be ErrFilter", bad)
    		}
    	}
    	for _, bad := range []string{"", "a/+", "a/#", "\\xff", "a\\x00"} {
    		if _, err := b.Publish(bad, nil, false); !errors.Is(err, ErrTopic) {
    			t.Errorf("Publish(%q) should be ErrTopic", bad)
    		}
    	}
    	if !b.Unsubscribe(ids["#"]) || b.Unsubscribe(ids["#"]) || b.Unsubscribe(999) {
    		t.Fatal("unsubscribe")
    	}
    	if got := pub("a//b"); !reflect.DeepEqual(got, []string{"a//b"}) {
    		t.Fatal("after unsubscribe", got)
    	}
    	empty, _ := b.Publish("nobody/here/at/all", nil, false)
    	if empty == nil || len(empty) != 0 {
    		t.Fatal("want empty non-nil slice")
    	}
    	p := []byte("21C")
    	b.Publish("home/kitchen/temp", p, true)
    	p[0] = 'X'
    	b.Publish("home/hall/temp", []byte("19C"), true)
    	b.Publish("home/hall/temp", []byte("18C"), true)
    	b.Publish("$SYS/uptime", []byte("1"), true)
    	b.Publish("home/kitchen/hum", []byte("40"), true)
    	b.Publish("home/kitchen/hum", nil, true)
    	if v, ok := b.Retained("home/kitchen/temp"); !ok || string(v) != "21C" {
    		t.Fatal("retained payload must be copied", string(v))
    	}
    	if v, _ := b.Retained("home/hall/temp"); string(v) != "18C" {
    		t.Fatal("retained must be replaced")
    	}
    	id, ret, _ := b.Subscribe("home/+/temp")
    	if !reflect.DeepEqual(ret, []string{"home/hall/temp", "home/kitchen/temp"}) || id != 13 {
    		t.Fatal("retained on subscribe", ret, id)
    	}
    	_, ret, _ = b.Subscribe("#")
    	if !reflect.DeepEqual(ret, []string{"home/hall/temp", "home/kitchen/temp"}) {
    		t.Fatal("# must not see $ topics or deleted retained", ret)
    	}
    	_, ret, _ = b.Subscribe("nothing/+")
    	if ret == nil || len(ret) != 0 {
    		t.Fatal("empty retained list must be non-nil")
    	}
    	var wg sync.WaitGroup
    	for i := 0; i < 8; i++ {
    		wg.Add(1)
    		go func(i int) {
    			defer wg.Done()
    			for k := 0; k < 200; k++ {
    				id, _, _ := b.Subscribe(fmt.Sprintf("c/%d/+", i))
    				b.Publish(fmt.Sprintf("c/%d/x", i), []byte("v"), k%2 == 0)
    				b.Unsubscribe(id)
    			}
    		}(i)
    	}
    	wg.Wait()
    }
'''))

# ------------------------------------------------------------------------------------------------- 8 http range
_HR_BUG = d('''
    package httprange

    import (
    	"errors"
    	"strconv"
    	"strings"
    )

    // Range is an inclusive byte range.
    type Range struct{ Start, End int64 }

    var (
    	ErrInvalid       = errors.New("httprange: invalid Range header") // ignore the header, send 200
    	ErrUnsatisfiable = errors.New("httprange: unsatisfiable")        // send 416
    )

    // Parse interprets a Range header for a representation of `size` bytes.
    func Parse(header string, size int64) ([]Range, error) {
    	spec := strings.TrimPrefix(header, "bytes=")
    	var out []Range
    	for _, part := range strings.Split(spec, ",") {
    		a, b, _ := strings.Cut(part, "-")
    		start, _ := strconv.ParseInt(a, 10, 64)
    		end, err := strconv.ParseInt(b, 10, 64)
    		if err != nil {
    			end = size - 1
    		}
    		out = append(out, Range{start, end})
    	}
    	return out, nil
    }
''')
_HR_FIX = d('''
    package httprange

    import (
    	"errors"
    	"sort"
    	"strings"
    )

    // Range is an inclusive byte range.
    type Range struct{ Start, End int64 }

    var (
    	ErrInvalid       = errors.New("httprange: invalid Range header") // ignore the header, send 200
    	ErrUnsatisfiable = errors.New("httprange: unsatisfiable")        // send 416
    )

    const maxRanges = 100

    func digits(s string) (int64, bool) {
    	if s == "" || len(s) > 18 {
    		return 0, false
    	}
    	var v int64
    	for i := 0; i < len(s); i++ {
    		if s[i] < '0' || s[i] > '9' {
    			return 0, false
    		}
    		v = v*10 + int64(s[i]-'0')
    	}
    	return v, true
    }

    // Parse interprets a Range header for a representation of `size` bytes.
    func Parse(header string, size int64) ([]Range, error) {
    	unit, spec, ok := strings.Cut(header, "=")
    	if !ok || !strings.EqualFold(strings.TrimSpace(unit), "bytes") || strings.TrimSpace(unit) != unit {
    		return nil, ErrInvalid
    	}
    	parts := strings.Split(spec, ",")
    	var out []Range
    	n := 0
    	for _, part := range parts {
    		part = strings.Trim(part, " \\t")
    		if part == "" {
    			continue
    		}
    		n++
    		if n > maxRanges {
    			return nil, ErrInvalid
    		}
    		a, b, ok := strings.Cut(part, "-")
    		if !ok {
    			return nil, ErrInvalid
    		}
    		if a == "" {
    			suf, ok := digits(b)
    			if !ok {
    				return nil, ErrInvalid
    			}
    			if suf == 0 || size == 0 {
    				continue
    			}
    			if suf > size {
    				suf = size
    			}
    			out = append(out, Range{size - suf, size - 1})
    			continue
    		}
    		start, ok := digits(a)
    		if !ok {
    			return nil, ErrInvalid
    		}
    		end := size - 1
    		if b != "" {
    			e, ok := digits(b)
    			if !ok || e < start {
    				return nil, ErrInvalid
    			}
    			if e < end {
    				end = e
    			}
    		}
    		if start >= size {
    			continue
    		}
    		out = append(out, Range{start, end})
    	}
    	if n == 0 {
    		return nil, ErrInvalid
    	}
    	if len(out) == 0 {
    		return nil, ErrUnsatisfiable
    	}
    	sort.Slice(out, func(i, j int) bool { return out[i].Start < out[j].Start || (out[i].Start == out[j].Start && out[i].End < out[j].End) })
    	merged := []Range{out[0]}
    	for _, r := range out[1:] {
    		last := &merged[len(merged)-1]
    		if r.Start <= last.End+1 {
    			if r.End > last.End {
    				last.End = r.End
    			}
    		} else {
    			merged = append(merged, r)
    		}
    	}
    	return merged, nil
    }
''')
TASKS.append(_t("http-range", "multi-bug", "httprange", '''
    # httprange: parse HTTP Range headers correctly

    `Parse(header, size)` in `httprange.go` interprets a `Range` request header (RFC 9110 section 14) for a
    representation of `size` bytes. It accepts garbage and returns ranges past the end. Required:

    - Syntax: `bytes=` (unit case-insensitive, no spaces around it) followed by a comma-separated list where empty
      elements and optional spaces/tabs around elements are allowed. Each element is `first-last`, `first-` or
      `-suffix` with ASCII decimal numbers (at most 18 digits). Anything else, `last < first`, no elements at all,
      or more than 100 elements is `ErrInvalid` (the server ignores the header).
    - `first-last` with `last >= size` is clamped to `size-1`; `first-` runs to the end; `-suffix` selects the last
      `suffix` bytes (the whole representation if `suffix >= size`).
    - Unsatisfiable elements (`first >= size`, `-0`, or any element when `size == 0`) are dropped; if nothing is left,
      return `ErrUnsatisfiable` (416).
    - The result is sorted by start and coalesced: overlapping or adjacent ranges are merged.
''', {"httprange.go": _HR_BUG}, {"httprange.go": _HR_FIX}, '''
    import "testing"

    func TestSmoke(t *testing.T) {
    	r, err := Parse("bytes=0-99", 1000)
    	if err != nil || len(r) != 1 || r[0].End != 99 {
    		t.Fatal(r, err)
    	}
    }
''', '''
    import (
    	"errors"
    	"fmt"
    	"reflect"
    	"strings"
    	"testing"
    )

    func TestHidden(t *testing.T) {
    	type R = []Range
    	good := []struct {
    		h    string
    		size int64
    		want R
    	}{
    		{"bytes=0-499", 1000, R{{0, 499}}}, {"bytes=500-", 1000, R{{500, 999}}}, {"bytes=-200", 1000, R{{800, 999}}},
    		{"bytes=-5000", 1000, R{{0, 999}}}, {"bytes=0-0,-1", 1000, R{{0, 0}, {999, 999}}}, {"bytes=900-2000", 1000, R{{900, 999}}},
    		{"BYTES=1-2", 10, R{{1, 2}}}, {"bytes= 0-1 ,\\t4-5, ,", 10, R{{0, 1}, {4, 5}}}, {"bytes=5-9,0-4", 10, R{{0, 9}}},
    		{"bytes=0-3,2-6,8-8", 10, R{{0, 6}, {8, 8}}}, {"bytes=6-7,5-5", 10, R{{5, 7}}}, {"bytes=0-1,1000-2000", 10, R{{0, 1}}},
    		{"bytes=-0,0-0", 10, R{{0, 0}}}, {"bytes=9-", 10, R{{9, 9}}}, {"bytes=0-999999999999999999", 10, R{{0, 9}}},
    		{"bytes=3-3,3-3", 10, R{{3, 3}}}, {"bytes=1-1,3-3", 10, R{{1, 1}, {3, 3}}}, {"bytes=1-1,2-2", 10, R{{1, 2}}},
    	}
    	for _, c := range good {
    		got, err := Parse(c.h, c.size)
    		if err != nil || !reflect.DeepEqual(got, c.want) {
    			t.Errorf("Parse(%q, %d) = %v, %v; want %v", c.h, c.size, got, err, c.want)
    		}
    	}
    	for _, h := range []string{"bytes=10-", "bytes=-0", "bytes=10-20,15-", "bytes=-0,-0"} {
    		if _, err := Parse(h, 10); !errors.Is(err, ErrUnsatisfiable) {
    			t.Errorf("Parse(%q) should be unsatisfiable, got %v", h, err)
    		}
    	}
    	if _, err := Parse("bytes=0-0", 0); !errors.Is(err, ErrUnsatisfiable) {
    		t.Error("empty representation")
    	}
    	if _, err := Parse("bytes=-5", 0); !errors.Is(err, ErrUnsatisfiable) {
    		t.Error("empty representation suffix")
    	}
    	bad := []string{"", "bytes", "bytes=", "bytes=,", "bits=0-1", "bytes =0-1", " bytes=0-1", "bytes=a-b", "bytes=5-1", "bytes=-",
    		"bytes=1", "bytes=1-2-3", "bytes=+1-2", "bytes=1--2", "bytes=0x1-2", "bytes=1-2;x", "bytes=1 -2", "bytes=1234567890123456789-",
    		"bytes=--1", "bytes=-1-2", "bytes=١-2", "items=0-1"}
    	for _, h := range bad {
    		if _, err := Parse(h, 100); !errors.Is(err, ErrInvalid) {
    			t.Errorf("Parse(%q) should be invalid", h)
    		}
    	}
    	many := "bytes=" + strings.Repeat("0-0,", 100) + "0-0"
    	if _, err := Parse(many, 10); !errors.Is(err, ErrInvalid) {
    		t.Error("more than 100 ranges must be invalid")
    	}
    	ok100 := "bytes=" + strings.TrimSuffix(strings.Repeat("0-0,", 100), ",")
    	if r, err := Parse(ok100, 10); err != nil || len(r) != 1 {
    		t.Error("100 ranges are fine", err)
    	}
    	_ = fmt.Sprint()
    }
'''))

# ------------------------------------------------------------------------------------------------- 9 hash ring
_HRING_BUG = d('''
    package ring

    import (
    	"hash/crc32"
    	"sort"
    	"strconv"
    )

    // Ring is a consistent-hash ring with virtual nodes.
    type Ring struct {
    	replicas int
    	hashes   []uint32
    	owner    map[uint32]string
    }

    func New(replicas int) *Ring {
    	return &Ring{replicas: replicas, owner: map[uint32]string{}}
    }

    func (r *Ring) Add(node string) {
    	for i := 0; i < r.replicas; i++ {
    		h := crc32.ChecksumIEEE([]byte(node + strconv.Itoa(i)))
    		r.hashes = append(r.hashes, h)
    		r.owner[h] = node
    	}
    	sort.Slice(r.hashes, func(i, j int) bool { return r.hashes[i] < r.hashes[j] })
    }

    func (r *Ring) Remove(node string) {
    	delete(r.owner, crc32.ChecksumIEEE([]byte(node)))
    }

    // Get returns the node owning key.
    func (r *Ring) Get(key string) string {
    	h := crc32.ChecksumIEEE([]byte(key))
    	i := sort.Search(len(r.hashes), func(i int) bool { return r.hashes[i] > h })
    	return r.owner[r.hashes[i]]
    }
''')
_HRING_FIX = d('''
    package ring

    import (
    	"hash/crc32"
    	"sort"
    	"strconv"
    	"sync"
    )

    type point struct {
    	hash uint32
    	node string
    }

    // Ring is a consistent-hash ring with virtual nodes.
    type Ring struct {
    	mu       sync.RWMutex
    	replicas int
    	points   []point
    	nodes    map[string]bool
    }

    func New(replicas int) *Ring {
    	if replicas < 1 {
    		replicas = 1
    	}
    	return &Ring{replicas: replicas, nodes: map[string]bool{}}
    }

    func vhash(node string, i int) uint32 {
    	return crc32.ChecksumIEEE([]byte(node + "#" + strconv.Itoa(i)))
    }

    func (r *Ring) Add(node string) bool {
    	r.mu.Lock()
    	defer r.mu.Unlock()
    	if node == "" || r.nodes[node] {
    		return false
    	}
    	r.nodes[node] = true
    	for i := 0; i < r.replicas; i++ {
    		r.points = append(r.points, point{vhash(node, i), node})
    	}
    	sort.Slice(r.points, func(i, j int) bool {
    		if r.points[i].hash != r.points[j].hash {
    			return r.points[i].hash < r.points[j].hash
    		}
    		return r.points[i].node < r.points[j].node
    	})
    	return true
    }

    func (r *Ring) Remove(node string) bool {
    	r.mu.Lock()
    	defer r.mu.Unlock()
    	if !r.nodes[node] {
    		return false
    	}
    	delete(r.nodes, node)
    	kept := r.points[:0]
    	for _, p := range r.points {
    		if p.node != node {
    			kept = append(kept, p)
    		}
    	}
    	r.points = kept
    	return true
    }

    func (r *Ring) Len() int {
    	r.mu.RLock()
    	defer r.mu.RUnlock()
    	return len(r.nodes)
    }

    // GetN returns up to n distinct nodes for key, walking clockwise from the key's hash.
    func (r *Ring) GetN(key string, n int) []string {
    	r.mu.RLock()
    	defer r.mu.RUnlock()
    	out := []string{}
    	if len(r.points) == 0 || n <= 0 {
    		return out
    	}
    	h := crc32.ChecksumIEEE([]byte(key))
    	i := sort.Search(len(r.points), func(i int) bool { return r.points[i].hash >= h })
    	seen := map[string]bool{}
    	for k := 0; k < len(r.points) && len(out) < n; k++ {
    		p := r.points[(i+k)%len(r.points)]
    		if !seen[p.node] {
    			seen[p.node] = true
    			out = append(out, p.node)
    		}
    	}
    	return out
    }

    // Get returns the node owning key ("" for an empty ring).
    func (r *Ring) Get(key string) string {
    	if got := r.GetN(key, 1); len(got) == 1 {
    		return got[0]
    	}
    	return ""
    }
''')
TASKS.append(_t("hash-ring", "multi-bug-extend", "ring", '''
    # ring: fix the consistent-hash ring

    `ring.go` places `replicas` virtual points per node on a 32-bit ring and maps each key to the first point
    clockwise. It panics when the key hashes past the last point, `Remove` leaves the node's points behind, adding
    a node twice duplicates its points, and it is not safe for concurrent use. Required:

    - Virtual point `i` (0-based) of node `n` is at `crc32.ChecksumIEEE([]byte(n + "#" + strconv.Itoa(i)))`; a key is at
      `crc32.ChecksumIEEE([]byte(key))`. A key belongs to the first point whose hash is `>=` the key's hash, wrapping
      around to the first point after the largest. Points with equal hashes are ordered by node name.
    - `Add(node) bool` returns `false` (and changes nothing) for `""` or an existing node; `Remove(node) bool`
      removes all its points (`false` if absent). New: `Len()` is the number of nodes. `New(replicas)` treats values
      below 1 as 1.
    - `Get(key)` returns the owner, or `""` for an empty ring. New: `GetN(key, n)` returns up to `n` DISTINCT nodes
      in clockwise order starting from the owner (empty, non-nil slice for an empty ring or `n <= 0`).
    - Safe for concurrent use.
''', {"ring.go": _HRING_BUG}, {"ring.go": _HRING_FIX}, '''
    import "testing"

    func TestSmoke(t *testing.T) {
    	r := New(10)
    	r.Add("a")
    	if r.Get("key") != "a" {
    		t.Fatal("single node owns everything")
    	}
    }
''', '''
    import (
    	"fmt"
    	"hash/crc32"
    	"reflect"
    	"sort"
    	"strconv"
    	"sync"
    	"testing"
    )

    type pt struct {
    	h uint32
    	n string
    }

    func model(nodes []string, rep int) []pt {
    	var ps []pt
    	for _, n := range nodes {
    		for i := 0; i < rep; i++ {
    			ps = append(ps, pt{crc32.ChecksumIEEE([]byte(n + "#" + strconv.Itoa(i))), n})
    		}
    	}
    	sort.Slice(ps, func(i, j int) bool { return ps[i].h < ps[j].h || (ps[i].h == ps[j].h && ps[i].n < ps[j].n) })
    	return ps
    }

    func owner(ps []pt, key string, k int) []string {
    	h := crc32.ChecksumIEEE([]byte(key))
    	i := 0
    	for i < len(ps) && ps[i].h < h {
    		i++
    	}
    	var out []string
    	seen := map[string]bool{}
    	for j := 0; j < len(ps) && len(out) < k; j++ {
    		p := ps[(i+j)%len(ps)]
    		if !seen[p.n] {
    			seen[p.n] = true
    			out = append(out, p.n)
    		}
    	}
    	return out
    }

    func TestHidden(t *testing.T) {
    	r := New(0)
    	if r.Get("x") != "" || len(r.GetN("x", 3)) != 0 || r.GetN("x", 3) == nil {
    		t.Fatal("empty ring")
    	}
    	r.Add("solo")
    	if r.Get("anything") != "solo" || !reflect.DeepEqual(r.GetN("k", 5), []string{"solo"}) {
    		t.Fatal("replicas<1 must mean 1")
    	}
    	r = New(40)
    	nodes := []string{"cache-a", "cache-b", "cache-c", "cache-d", "cache-e"}
    	for _, n := range nodes {
    		if !r.Add(n) {
    			t.Fatal("add")
    		}
    	}
    	if r.Add("cache-a") || r.Add("") || r.Len() != 5 {
    		t.Fatal("duplicate add")
    	}
    	ps := model(nodes, 40)
    	maxKey := ""
    	for i := 0; i < 20000; i++ {
    		k := "key-" + strconv.Itoa(i)
    		if crc32.ChecksumIEEE([]byte(k)) > ps[len(ps)-1].h {
    			maxKey = k
    		}
    		if want := owner(ps, k, 1)[0]; r.Get(k) != want {
    			t.Fatalf("Get(%q) = %q, want %q", k, r.Get(k), want)
    		}
    		if i%50 == 0 {
    			if got, want := r.GetN(k, 3), owner(ps, k, 3); !reflect.DeepEqual(got, want) {
    				t.Fatalf("GetN(%q) = %v, want %v", k, got, want)
    			}
    		}
    	}
    	if maxKey == "" {
    		t.Fatal("test needs a wrapping key")
    	}
    	if got := r.GetN("z", 0); got == nil || len(got) != 0 {
    		t.Fatal("GetN n=0")
    	}
    	if len(r.GetN("z", 99)) != 5 {
    		t.Fatal("GetN must cap at node count")
    	}
    	before := map[string]string{}
    	for i := 0; i < 5000; i++ {
    		k := "m" + strconv.Itoa(i)
    		before[k] = r.Get(k)
    	}
    	if !r.Remove("cache-c") || r.Remove("cache-c") || r.Remove("nope") || r.Len() != 4 {
    		t.Fatal("remove")
    	}
    	moved := 0
    	for k, was := range before {
    		now := r.Get(k)
    		if now == "cache-c" {
    			t.Fatal("removed node still owns keys")
    		}
    		if was != "cache-c" && now != was {
    			moved++
    		}
    	}
    	if moved != 0 {
    		t.Fatalf("%d keys moved between surviving nodes", moved)
    	}
    	ps = model([]string{"cache-a", "cache-b", "cache-d", "cache-e"}, 40)
    	for i := 0; i < 3000; i++ {
    		k := strconv.Itoa(i)
    		if r.Get(k) != owner(ps, k, 1)[0] {
    			t.Fatal("after remove")
    		}
    	}
    	var wg sync.WaitGroup
    	for g := 0; g < 8; g++ {
    		wg.Add(1)
    		go func(g int) {
    			defer wg.Done()
    			for i := 0; i < 300; i++ {
    				n := fmt.Sprintf("tmp-%d-%d", g, i%5)
    				r.Add(n)
    				_ = r.Get(n)
    				_ = r.GetN(n, 2)
    				r.Remove(n)
    			}
    		}(g)
    	}
    	wg.Wait()
    	if r.Len() != 4 {
    		t.Fatal("concurrent churn", r.Len())
    	}
    }
'''))
