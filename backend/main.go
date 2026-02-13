/*
Stratify — Go API Server
================================
HTTP gateway for the Stratify pipeline.
Proxies ML requests to the Python bridge, handles file uploads,
and serves the React frontend.

Run:

	cd backend && go run main.go
*/
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"mime/multipart"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"
	"github.com/go-chi/cors"
)

// ── Configuration ──────────────────────────────────────────────

var (
	listenAddr = envOr("LISTEN_ADDR", ":8080")
	bridgeURL  = envOr("BRIDGE_URL", "http://localhost:9090")
	uploadDir  = envOr("UPLOAD_DIR", "./uploads")
)

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

// ── JSON helpers ───────────────────────────────────────────────

func jsonError(w http.ResponseWriter, msg string, code int) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(map[string]string{"error": msg})
}

func jsonOK(w http.ResponseWriter, data interface{}) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(data)
}

// ── SSE helpers ────────────────────────────────────────────────

type sseClient struct {
	events chan string
	done   chan struct{}
}

var (
	sseClients   = make(map[*sseClient]bool)
	sseBroadcast = make(chan string, 64)
)

func sseHub() {
	for msg := range sseBroadcast {
		for c := range sseClients {
			select {
			case c.events <- msg:
			default:
			}
		}
	}
}

func broadcastEvent(eventType, data string) {
	payload := fmt.Sprintf(`{"type":"%s","data":%s,"timestamp":"%s"}`,
		eventType, data, time.Now().Format(time.RFC3339))
	sseBroadcast <- payload
}

// ── Handlers ───────────────────────────────────────────────────

func handleUpload(w http.ResponseWriter, r *http.Request) {
	// Parse multipart (max 50MB)
	if err := r.ParseMultipartForm(50 << 20); err != nil {
		jsonError(w, "Failed to parse upload: "+err.Error(), http.StatusBadRequest)
		return
	}

	file, header, err := r.FormFile("pdf")
	if err != nil {
		jsonError(w, "No file in request", http.StatusBadRequest)
		return
	}
	defer file.Close()

	// Validate extension
	ext := strings.ToLower(filepath.Ext(header.Filename))
	if ext != ".pdf" {
		jsonError(w, "Only PDF files are accepted", http.StatusBadRequest)
		return
	}

	// Save to upload dir
	os.MkdirAll(uploadDir, 0o755)
	savePath := filepath.Join(uploadDir, fmt.Sprintf("%d_%s", time.Now().UnixMilli(), header.Filename))

	out, err := os.Create(savePath)
	if err != nil {
		jsonError(w, "Failed to save file: "+err.Error(), http.StatusInternalServerError)
		return
	}
	defer out.Close()

	if _, err = io.Copy(out, file); err != nil {
		jsonError(w, "Failed to write file: "+err.Error(), http.StatusInternalServerError)
		return
	}

	// Get absolute path
	absPath, _ := filepath.Abs(savePath)

	// Broadcast: ingestion started
	broadcastEvent("ingestion_start", fmt.Sprintf(`{"file":"%s"}`, header.Filename))

	// Forward to Python bridge
	reqBody, _ := json.Marshal(map[string]string{"pdf_path": absPath})
	resp, err := http.Post(bridgeURL+"/ingest", "application/json", bytes.NewReader(reqBody))
	if err != nil {
		broadcastEvent("ingestion_error", fmt.Sprintf(`{"error":"%s"}`, err.Error()))
		jsonError(w, "Bridge unreachable: "+err.Error(), http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(resp.Body)

	if resp.StatusCode != http.StatusOK {
		broadcastEvent("ingestion_error", string(body))
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(resp.StatusCode)
		w.Write(body)
		return
	}

	// Broadcast: ingestion complete
	broadcastEvent("ingestion_complete", string(body))

	w.Header().Set("Content-Type", "application/json")
	w.Write(body)
}

func handleQuery(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Question string `json:"question"`
		Query    string `json:"query"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		jsonError(w, "Invalid JSON", http.StatusBadRequest)
		return
	}
	q := req.Question
	if q == "" {
		q = req.Query
	}
	if strings.TrimSpace(q) == "" {
		jsonError(w, "Query is required", http.StatusBadRequest)
		return
	}

	broadcastEvent("query_start", fmt.Sprintf(`{"query":"%s"}`, q))

	reqBody, _ := json.Marshal(map[string]string{"query": q})
	resp, err := http.Post(bridgeURL+"/retrieve", "application/json", bytes.NewReader(reqBody))
	if err != nil {
		broadcastEvent("query_error", fmt.Sprintf(`{"error":"%s"}`, err.Error()))
		jsonError(w, "Bridge unreachable: "+err.Error(), http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(resp.Body)
	broadcastEvent("query_complete", string(body))

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(resp.StatusCode)
	w.Write(body)
}

func handleRetrieve(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Query string `json:"query"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		jsonError(w, "Invalid JSON", http.StatusBadRequest)
		return
	}
	if strings.TrimSpace(req.Query) == "" {
		jsonError(w, "Query is required", http.StatusBadRequest)
		return
	}

	broadcastEvent("retrieve_start", fmt.Sprintf(`{"query":"%s"}`, req.Query))

	reqBody, _ := json.Marshal(map[string]string{"query": req.Query})
	resp, err := http.Post(bridgeURL+"/retrieve", "application/json", bytes.NewReader(reqBody))
	if err != nil {
		jsonError(w, "Bridge unreachable: "+err.Error(), http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(resp.Body)
	broadcastEvent("retrieve_complete", string(body))

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(resp.StatusCode)
	w.Write(body)
}

func handleGenerate(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Query string `json:"query"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		jsonError(w, "Invalid JSON", http.StatusBadRequest)
		return
	}
	if strings.TrimSpace(req.Query) == "" {
		jsonError(w, "Query is required", http.StatusBadRequest)
		return
	}

	reqBody, _ := json.Marshal(map[string]string{"query": req.Query})
	resp, err := http.Post(bridgeURL+"/generate", "application/json", bytes.NewReader(reqBody))
	if err != nil {
		jsonError(w, "Bridge unreachable: "+err.Error(), http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	w.Header().Set("Content-Type", "application/json")
	io.Copy(w, resp.Body)
}

func handleStatus(w http.ResponseWriter, r *http.Request) {
	resp, err := http.Get(bridgeURL + "/status")
	if err != nil {
		jsonError(w, "Bridge unreachable", http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	w.Header().Set("Content-Type", "application/json")
	io.Copy(w, resp.Body)
}

func handleFeedback(w http.ResponseWriter, r *http.Request) {
	limit := r.URL.Query().Get("limit")
	url := bridgeURL + "/feedback"
	if limit != "" {
		url += "?limit=" + limit
	}

	resp, err := http.Get(url)
	if err != nil {
		jsonError(w, "Bridge unreachable", http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	w.Header().Set("Content-Type", "application/json")
	io.Copy(w, resp.Body)
}

func handleEvents(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "Streaming not supported", http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	client := &sseClient{
		events: make(chan string, 16),
		done:   make(chan struct{}),
	}
	sseClients[client] = true
	defer func() {
		delete(sseClients, client)
		close(client.done)
	}()

	// Send initial connection event
	fmt.Fprintf(w, "data: {\"type\":\"connected\"}\n\n")
	flusher.Flush()

	for {
		select {
		case msg := <-client.events:
			fmt.Fprintf(w, "data: %s\n\n", msg)
			flusher.Flush()
		case <-r.Context().Done():
			return
		}
	}
}

func handleHealth(w http.ResponseWriter, r *http.Request) {
	// Check bridge health
	resp, err := http.Get(bridgeURL + "/health")
	bridgeOK := err == nil && resp != nil && resp.StatusCode == 200
	if resp != nil {
		resp.Body.Close()
	}

	jsonOK(w, map[string]interface{}{
		"status": "ok",
		"bridge": bridgeOK,
		"time":   time.Now().Format(time.RFC3339),
	})
}

// ── Unused import guard ────────────────────────────────────────
var _ multipart.File

// ── Main ───────────────────────────────────────────────────────

func main() {
	r := chi.NewRouter()

	// Middleware
	r.Use(middleware.Logger)
	r.Use(middleware.Recoverer)
	r.Use(middleware.Timeout(300 * time.Second))
	r.Use(cors.Handler(cors.Options{
		AllowedOrigins:   []string{"http://localhost:5173", "http://localhost:8080"},
		AllowedMethods:   []string{"GET", "POST", "OPTIONS"},
		AllowedHeaders:   []string{"Content-Type"},
		AllowCredentials: true,
		MaxAge:           300,
	}))

	// API routes
	r.Route("/api", func(r chi.Router) {
		r.Post("/upload", handleUpload)
		r.Post("/retrieve", handleRetrieve)
		r.Post("/generate", handleGenerate)
		r.Post("/query", handleQuery) // legacy
		r.Get("/status", handleStatus)
		r.Get("/feedback", handleFeedback)
		r.Get("/events", handleEvents)
		r.Get("/health", handleHealth)
	})

	// Serve React build (production)
	frontendDir := "../frontend/dist"
	if _, err := os.Stat(frontendDir); err == nil {
		fileServer := http.FileServer(http.Dir(frontendDir))
		r.Get("/*", func(w http.ResponseWriter, r *http.Request) {
			// Try to serve the file; if not found, serve index.html (SPA)
			path := filepath.Join(frontendDir, r.URL.Path)
			if _, err := os.Stat(path); os.IsNotExist(err) {
				http.ServeFile(w, r, filepath.Join(frontendDir, "index.html"))
				return
			}
			fileServer.ServeHTTP(w, r)
		})
	}

	// Start SSE hub
	go sseHub()

	fmt.Printf("🚀 Stratify Go server starting on %s\n", listenAddr)
	fmt.Printf("   Bridge URL: %s\n", bridgeURL)
	log.Fatal(http.ListenAndServe(listenAddr, r))
}
