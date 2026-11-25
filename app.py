import sys
import os

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from flask import Flask, render_template, send_from_directory, redirect
from app.routes.caption_routes import caption_routes, start_background_warmup


app = Flask(
    __name__,
    template_folder="frontend/templates",
    static_folder="frontend/static"
)

app.register_blueprint(caption_routes)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/audio")
def audio():
    return render_template("audio.html")


@app.route("/enhance")
def enhance():
    return redirect("/")


@app.route("/outputs/<path:filename>")
def serve_output(filename):
    return send_from_directory("outputs", filename)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    start_background_warmup()
    print(f"\n🚀 Multimodal Caption Generator running on http://127.0.0.1:{port} ...")
    app.run(debug=False, use_reloader=False, host="127.0.0.1", port=port)
