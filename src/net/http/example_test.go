package http

func ExampleServer() {
	var mux ServeMux
	var body = []byte("ok\n") // Construct once, outside the request handler.
	mux.HandleFunc("/health", func(w ResponseWriter, r *Request) {
		w.Header().Set("Content-Type", "text/plain")
		w.Write(body)
	})
	server := Server{
		Addr: ":8080", Handler: &mux,
		MaxConnections: 2, MaxHeaderBytes: 1024,
	}
	server.ListenAndServe()
}
