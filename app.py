from flask import Flask, request, jsonify
import subprocess
import os
import json
import sys

app = Flask(__name__)
python_path = sys.executable
@app.route("/transcript", methods=["GET"])
def get_transcript():
    url = request.args.get("url")
    if not url:
        return jsonify({"error": "Missing URL"}), 400

    try:
        script_path = os.path.join(os.path.dirname(__file__), "transcript.py")

        process = subprocess.Popen(
            [python_path, script_path, url.strip()],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,   # keep separate
        )
        output, errors = process.communicate()

        result = output.decode("utf-8")
        error_logs = errors.decode("utf-8")

        # 👇 stderr goes to VS Code terminal, not Postman
        if error_logs:
            sys.stderr.write(error_logs)

        if process.returncode != 0 or "\"error\"" in result:
            try:
                error_data = json.loads(result)
                error_message = error_data.get("error", "").lower()

                if "yt-dlp failed" in error_message:
                    return jsonify({"error": "Invalid URL or video not accessible"}), 400
                elif "subtitles not found" in error_message:
                    return jsonify({"error": "No subtitles available for this video"}), 404
                elif "failed to clean vtt" in error_message:
                    return jsonify({"error": "Transcript formatting failed"}), 500
                else:
                    return jsonify({"error": error_data.get("error", "Unknown error occurred")}), 500

            except json.JSONDecodeError:
                # ⚠️ Postman won’t see logs anymore, just clean error JSON
                return jsonify({"error": "Transcript failed"}), 500

        try:
            parsed = json.loads(result)
            if isinstance(parsed, dict) and "transcript" in parsed:
                return jsonify({
                    "method": parsed.get("method", "unknown"),
                    "transcript": parsed["transcript"]
                }), 200
            elif isinstance(parsed, str):
                return jsonify({
                    "method": "yt-dlp subtitles",
                    "transcript": parsed
                }), 200
        except json.JSONDecodeError:
            return result, 200, {"Content-Type": "text/plain"}

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)