from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hrs_aging.demo_support import TARGET_RESULTS_DIRS, load_demo_bundle, profile_to_task_features
from hrs_aging.webapp_support import build_bootstrap_payload, build_prediction_payload


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).resolve().parent / "templates"),
        static_folder=str(Path(__file__).resolve().parent / "static"),
    )
    app.config["JSON_SORT_KEYS"] = False

    @lru_cache(maxsize=1)
    def get_bundles():
        return {target_mode: load_demo_bundle(ROOT, target_mode) for target_mode in TARGET_RESULTS_DIRS}

    @lru_cache(maxsize=1)
    def get_bootstrap():
        return build_bootstrap_payload(ROOT)

    @app.get("/")
    def index():
        return render_template("index.html", bootstrap_payload=get_bootstrap())

    @app.get("/api/bootstrap")
    def bootstrap():
        return jsonify(get_bootstrap())

    @app.post("/api/predict/<target_mode>")
    def predict(target_mode: str):
        bundles = get_bundles()
        if target_mode not in bundles:
            abort(404)

        payload = request.get_json(silent=True) or {}
        bundle = bundles[target_mode]

        try:
            profile = profile_to_task_features(
                bundle=bundle,
                sex=str(payload["sex"]),
                age=float(payload["age"]),
                height_cm=float(payload["height_cm"]),
                weight_kg=float(payload["weight_kg"]),
                fi=float(payload["fi"]),
                fi_prev=float(payload["fi_prev"]),
                fi_prev_prev=float(payload["fi_prev_prev"]),
                previous_weight_kg=float(payload["previous_weight_kg"]),
                selected_binary={key: int(value) for key, value in payload.get("selected_binary", {}).items()},
            )
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify({"error": f"Invalid profile payload: {exc}"}), 400

        if target_mode == "transition_to_frailty" and profile["fi"] >= 0.25:
            return jsonify({"error": "Transition-to-frailty scoring requires current frailty index below 0.25."}), 400

        return jsonify(build_prediction_payload(bundle, profile))

    @app.get("/report/download")
    def download_report():
        return send_file(
            ROOT / "Report" / "hrs_project_report.pdf",
            as_attachment=True,
            download_name="hrs_project_report.pdf",
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True, port=8000)
