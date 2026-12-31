"""Start the DeepLens website:  python run.py   (no Streamlit required)."""
import sys, webbrowser, threading
from backend import config as cfg


def main() -> None:
    from backend.app import create_app
    app = create_app()
    url = f"http://{cfg.HOST}:{cfg.PORT}"
    print(f"\n  DeepLens is running at {url}\n  Press Ctrl+C to stop.\n")
    if "--no-browser" not in sys.argv and not cfg.DEBUG:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    try:
        from waitress import serve                       # production-grade server if installed
        serve(app, host=cfg.HOST, port=cfg.PORT, threads=4)
    except ImportError:
        app.run(host=cfg.HOST, port=cfg.PORT, debug=cfg.DEBUG, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
