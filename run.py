"""Development server:  python run.py   (use gunicorn + wsgi.py in production)."""
import os

from app import create_app

app = create_app()

if __name__ == "__main__":
    # use_reloader=False: the reloader would start a second process and load the model twice.
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=app.config["DEBUG"],
        use_reloader=False,
        threaded=True,
    )
