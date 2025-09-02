import requests
import subprocess
import os
import re
import uuid
import sys
import json
import logging
from youtube_transcript_api import YouTubeTranscriptApi
from urllib.parse import urlparse, parse_qs
from youtube_transcript_api.formatters import TextFormatter
import asyncio
from playwright.async_api import async_playwright
import urllib.parse
import shlex
import whisper
import warnings
#from faster_whisper import WhisperModel


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
#changes reflecteddddddddddd************************************
# Set up logging to file
log_file_path = os.path.join(BASE_DIR, "transcript_debug.log")
logging.basicConfig(
    filename=log_file_path,
    filemode='a',  # Append mode
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'

)
async def get_mp3_url(url: str):
    logging.info("get mp3 url first....")
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=60000)
            await page.wait_for_timeout(5000)  # extra buffer
            mp3_href = await page.locator("a[href$='.mp3']").get_attribute("href")
            if mp3_href:
                logging.info(f"[CVTV] Found MP3 link in DOM: {mp3_href}")
                return mp3_href
        except Exception as e:
            logging.error(f"[CVTV] Failed to load page or extract MP3: {e}")
        finally:
            await browser.close()
    return None


async def get_mp3_url_old(url: str):
    """
    Use Playwright to scrape the Audio download link from CVTV DOM.
    """
    logging.info("get mp3 url first....")
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        #await page.goto(url, wait_until="networkidle")
        await page.goto(url, wait_until="domcontentloaded", timeout=60000)

        try:
            mp3_href = await page.locator("a[href$='.mp3']").get_attribute("href")
            if mp3_href:
                logging.info(f"[CVTV] Found MP3 link in DOM: {mp3_href}")
                return mp3_href
        except Exception as e:
            print(f"[CVTV] Failed to extract MP3 link: {e}")
        finally:
            await browser.close()

    return None


async def process_cvtv(url):
    """
    Full pipeline for CVTV:
    1. Try MP3 download link from DOM
    2. If no MP3, capture .m3u8 with Playwright
    3. Download audio (yt-dlp/ffmpeg)
    4. Transcribe with Whisper
    """
    # --- Step 1: Try MP3 ---
    mp3_url = await get_mp3_url(url)
    if mp3_url:
        logging.info(f"[CVTV] Found MP3: {mp3_url}")
        uid = str(uuid.uuid4())
        audio_file = f"audio_{uid}.mp3"

        logging.info(f"[CVTV] Downloading MP3: {mp3_url}")
        resp = requests.get(mp3_url, stream=True)
        with open(audio_file, "wb") as f:
            for chunk in resp.iter_content(8192):
                f.write(chunk)

        try:
            transcript = run_whisper_openai(audio_file, whisper_model="tiny")
            return transcript
        finally:
            if os.path.exists(audio_file):
                os.remove(audio_file)
                logging.info(f"[Cleanup] Deleted {audio_file}")

    # --- Step 2: Try m3u8 ---
    logging.info("[CVTV] MP3 not found. Trying to capture .m3u8 ...")
    m3u8_url = await get_m3u8(url)
    if not m3u8_url:
        return json.dumps({"error": "Failed to capture MP3 or m3u8 stream"})

    # --- Step 3: Download audio ---
    # Option A: yt-dlp
    # audio_file = download_audio(m3u8_url)

    # Option B: ffmpeg (direct extraction, often faster)
    audio_file = download_audio_ffmpeg(m3u8_url)
    if not audio_file:
        return json.dumps({"error": "Failed to extract audio from m3u8"})

    # --- Step 4: Run Whisper ---
    transcript = run_whisper_transcription(audio_file, whisper_model="base")

    #if os.path.exists(audio_file):
        #os.remove(audio_file)
        #logging.info(f"[Cleanup] Deleted {audio_file}")

    return transcript


def run_faster_whisper_transcription(file_path: str, whisper_model="base"):
    """
    Convert MP3 → WAV (16kHz mono) and transcribe with Whisper.
    """
    logging.info(f"[Whisper] Starting transcription on {file_path}")

    # Convert MP3 to WAV
    wav_path = os.path.splitext(file_path)[0] + ".wav"
    try:
        subprocess.run([
            "ffmpeg", "-y",
            "-i", file_path,
            "-ar", "16000",   # sample rate 16kHz
            "-ac", "1",       # mono
            wav_path
        ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        logging.info(f"[Whisper] Converted to WAV: {wav_path}")
    except subprocess.CalledProcessError as e:
        logging.info(f"[FFmpeg] Failed: {e.stderr.decode()}")
        return {"error": f"FFmpeg failed: {e.stderr.decode()}"}

    # Load Whisper model and transcribe
    try:
        model = WhisperModel(whisper_model, device="cpu", compute_type="int8")

        #model = whisper.load_model(whisper_model)
        segments, info = model.transcribe(wav_path,language="en")
        #segments = list(segments)
        logging.info("1......................................")
        transcript_parts = []
        for i, seg in enumerate(segments):
            try:
                msg = f"[Segment {i}] {seg.start:.2f}s → {seg.end:.2f}s | {seg.text}"
                logging.info(msg)
                if seg.text:
                    logging.info(seg.text)
                    transcript_parts.append(seg.text.strip())
            except Exception as e:
                print(f"[Whisper Warning] Failed at segment {i}: {e}")
                continue
        
        logging.info("2......................................")

        transcript = " ".join(transcript_parts)

        logging.info("[Whisper] Transcription finished successfully.")
        return transcript

        #return {"text": result["text"]}
    except Exception as e:
        print(f"[Whisper] Failed: {e}")
        return {"error": str(e)}
    #finally:
        #if os.path.exists(wav_path):
            #os.remove(wav_path)
            #print(f"[Cleanup] Deleted {wav_path}")


def run_whisper_openai(file_path, whisper_model="tiny"):
    """
    Convert MP3 → WAV (16kHz mono) and transcribe with Whisper.
    """
    logging.info(f"[Whisper] Starting transcription on {file_path}")

    # Convert MP3 to WAV
    wav_path = os.path.splitext(file_path)[0] + ".wav"
    try:
        subprocess.run([
            "ffmpeg", "-y",
            "-i", file_path,
            "-ar", "16000",   # sample rate 16kHz
            "-ac", "1",       # mono
            wav_path
        ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        logging.info(f"[Whisper] Converted to WAV: {wav_path}")
    except subprocess.CalledProcessError as e:
        logging.info(f"[FFmpeg] Failed: {e.stderr.decode()}")
        return {"error": f"FFmpeg failed: {e.stderr.decode()}"}

    """
    Transcribe audio using OpenAI's whisper library.
    """
    try:
        model = whisper.load_model(whisper_model)  # tiny, base, small, medium, large
        result = model.transcribe(wav_path)
        logging.info(result["text"])
        return result["text"]
    except Exception as e:
        return {"error": str(e)}
    finally:
        # ✅ cleanup both wav and mp3
        for f in (wav_path, file_path):
            if os.path.exists(f):
                os.remove(f)
                logging.info(f"[Cleanup] Deleted {f}")


def get_video_id(url):
    if "youtu.be" in url:
        return url.split("/")[-1]
    elif "youtube.com" in url:
        return url.split("v=")[1].split("&")[0]
    return None



def format_transcript(raw_text):
    lines = raw_text.splitlines()
    cleaned = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        line = re.sub(r'^>>\s*', '', line)
        line = re.sub(r'\s*>>\s*', ' ', line)
        line = re.sub(r':\s*\.', ':', line)
        line = re.sub(r'\.\.+', '.', line)
        line = re.sub(r'\s{2,}', ' ', line)
        line = re.sub(r'\s*:\s*$', '', line)
        line = re.sub(r'\s*–\s*', '-', line)
        line = re.sub(r'\s+', ' ', line)

        if line:
            line = line[0].upper() + line[1:] if not line.isupper() else line
            cleaned.append(line)

    return "\n\n".join(cleaned)




def clean_vtt_to_text(vtt_file):
    text_lines = []
    try:
        with open(vtt_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or '-->' in line:
                    continue

                line = re.sub(r'<\d{2}:\d{2}:\d{2}\.\d{3}>', '', line)
                line = re.sub(r'</?[a-zA-Z0-9]>', '', line)
                line = re.sub(r'\[\s*&nbsp;.*?&nbsp;\s*\]', '', line, flags=re.IGNORECASE)
                if re.match(r'^\[\s*\]$', line):
                    continue

                text_lines.append(line)

        os.remove(vtt_file)
        raw_text = "\n".join(text_lines)
        cleaned_text = format_transcript(raw_text)

        output_dir = os.path.join(os.path.expanduser("~"), "Desktop", "transcript_output")
        os.makedirs(output_dir, exist_ok=True)

        output_file_path = os.path.join(output_dir, "clean_transcript.txt")
        with open(output_file_path, "w", encoding='utf-8') as out:
            out.write(cleaned_text)

        return cleaned_text

    except Exception as e:
        return json.dumps({"error": f"Failed to clean VTT: {e}"})

def run_whisper_transcription(file_path, whisper_model="tiny"):
    """
    Convert MP3 → WAV (16kHz mono) and transcribe with Whisper.
    """
    logging.info(f"[Whisper] Starting transcription on {file_path}")

    # Convert MP3 to WAV
    wav_path = os.path.splitext(file_path)[0] + ".wav"
    try:
        subprocess.run([
            "ffmpeg", "-y",
            "-i", file_path,
            "-ar", "16000",   # sample rate 16kHz
            "-ac", "1",       # mono
            wav_path
        ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        logging.info(f"[Whisper] Converted to WAV: {wav_path}")
    except subprocess.CalledProcessError as e:
        logging.error(f"[FFmpeg] Failed: {e.stderr}")
        return {"error": f"FFmpeg failed: {e.stderr.decode()}"}

    # Load Whisper model
    try:
        model = whisper.load_model(whisper_model)
        result = model.transcribe(wav_path)
        logging.info("[Whisper] Transcription finished successfully.")
        return {"text": result["text"]}
    except Exception as e:
        logging.error(f"[Whisper] Failed: {e}")
        return {"error": str(e)}
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)
            logging.info(f"[Cleanup] Deleted {wav_path}")



def download_subtitles(url):
    logging.info("catching vtt using yt-dlp")
    if url.endswith(".vtt"):
        return download_vtt_and_process(url)

    uid = str(uuid.uuid4())
    vtt_filename = f"{uid}.en.vtt"
    output_path = os.path.join(BASE_DIR, vtt_filename)

    try:
        result = subprocess.run(
            [
                "yt-dlp",
                "--cookies", "youtube.com_cookies.txt",
                "--write-sub",
                "--write-auto-sub",
                "--sub-lang", "en",
                "--skip-download",
                "-o", os.path.join(BASE_DIR, uid),
                url
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )

        if os.path.exists(output_path):
            return clean_vtt_to_text(output_path)
        else:
            logging.warning(f"yt-dlp ran, but .vtt file not found at: {output_path}")
            return json.dumps({"error": "Subtitles not found."})

    except subprocess.CalledProcessError as e:
        return json.dumps({"error": f"yt-dlp failed: {e.stderr.decode('utf-8')}"})

def download_vtt_and_process(vtt_url):
    try:
        logging.info(f"Downloading direct VTT file: {vtt_url}")
        vtt_response = requests.get(vtt_url, timeout=10)
        if vtt_response.status_code != 200:
            return json.dumps({"error": f"Failed to download VTT (HTTP {vtt_response.status_code})"})

        temp_vtt_path = os.path.join(BASE_DIR, f"{str(uuid.uuid4())}.vtt")
        with open(temp_vtt_path, "wb") as f:
            f.write(vtt_response.content)

        return clean_vtt_to_text(temp_vtt_path)

    except Exception as e:
        return json.dumps({"error": f"Exception while downloading VTT: {e}"})


async def get_m3u8(url):
    m3u8_url = None
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()

        async def handle_response(response):
            nonlocal m3u8_url
            if ".m3u8" in response.url:
                if "invintus.com" in response.url and response.url.endswith(".m3u8"):
                    m3u8_url = response.url
                    logging.info(f"[CVTV] Found direct m3u8: {m3u8_url}")
                else:
                    parsed = urllib.parse.urlparse(response.url)
                    qs = urllib.parse.parse_qs(parsed.query)
                    if "ma_re" in qs:
                        candidate = qs["ma_re"][0]
                        if candidate.endswith(".m3u8"):
                            m3u8_url = candidate
                            logging.info(f"[CVTV] Extracted clean m3u8: {m3u8_url}")

        page.on("response", handle_response)

        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=60000)
            await page.wait_for_timeout(5000)  # let requests fire
            try:
                await page.locator(".vjs-big-play-button").click(timeout=5000, force=True)
            except:
                logging.warning("[CVTV] Play button not clickable, skipping.")
            await page.wait_for_timeout(8000)
        except Exception as e:
            logging.error(f"[CVTV] Page navigation failed: {e}")
        finally:
            await browser.close()

    return m3u8_url

async def get_m3u8(url):
    m3u8_url = None
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()

        async def handle_response(response):
            nonlocal m3u8_url
            if ".m3u8" in response.url:
                if "invintus.com" in response.url and response.url.endswith(".m3u8"):
                    m3u8_url = response.url
                    logging.info(f"[CVTV] Found direct m3u8: {m3u8_url}")
                else:
                    parsed = urllib.parse.urlparse(response.url)
                    qs = urllib.parse.parse_qs(parsed.query)
                    if "ma_re" in qs:
                        candidate = qs["ma_re"][0]
                        if candidate.endswith(".m3u8"):
                            m3u8_url = candidate
                            logging.info(f"[CVTV] Extracted clean m3u8: {m3u8_url}")

        page.on("response", handle_response)

        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=60000)
            await page.wait_for_timeout(5000)  # let requests fire
            try:
                await page.locator(".vjs-big-play-button").click(timeout=5000, force=True)
            except:
                logging.warning("[CVTV] Play button not clickable, skipping.")
            await page.wait_for_timeout(8000)
        except Exception as e:
            logging.error(f"[CVTV] Page navigation failed: {e}")
        finally:
            await browser.close()

    return m3u8_url

async def get_m3u8_old(url):
    m3u8_url = None
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()

        async def handle_response(response):
            nonlocal m3u8_url
            if ".m3u8" in response.url:
                if "invintus.com" in response.url and response.url.endswith(".m3u8"):
                    # ✅ direct playlist
                    m3u8_url = response.url
                    logging.info(f"[CVTV] Found direct m3u8: {m3u8_url}")
                else:
                    # ✅ inside analytics → extract only ma_re= param
                    parsed = urllib.parse.urlparse(response.url)
                    qs = urllib.parse.parse_qs(parsed.query)
                    if "ma_re" in qs:
                        candidate = qs["ma_re"][0]
                        if candidate.endswith(".m3u8"):
                            m3u8_url = candidate
                            logging.info(f"[CVTV] Extracted clean m3u8 from analytics: {m3u8_url}")

        page.on("response", handle_response)

        await page.goto(url, wait_until="networkidle")
        try:
            await page.locator(".vjs-big-play-button").click(timeout=5000, force=True)
        except:
            logging.warning("[CVTV] Play button not clickable, skipping.")
        await page.wait_for_timeout(8000)
        await browser.close()
    return m3u8_url


def download_audio(m3u8_url):
    """
    Use yt-dlp to download audio as MP3.
    """
    uid = str(uuid.uuid4())
    audio_file = f"audio_{uid}.mp3"
    logging.info(f"[CVTV] Downloading audio to {audio_file}")
    subprocess.run(
        ["yt-dlp", "-x", "--audio-format", "mp3", "-o", audio_file, m3u8_url],
        check=True
    )
    return audio_file

def run_whisper(file_path, model="base"):
    whisper_script = f"""
import whisper, json, sys, traceback
try:
    model = whisper.load_model("{model}")
    result = model.transcribe(r"{file_path}")
    print(json.dumps({{"text": result["text"]}}))
except Exception as e:
    traceback.print_exc()
    sys.exit(1)
"""
    temp_script = "temp_whisper.py"
    with open(temp_script, "w", encoding="utf-8") as f:
        f.write(whisper_script)

    try:
        result = subprocess.run(
            ["python3", temp_script],
            check=True,
            capture_output=True,
            text=True
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        logging.error(f"[Whisper] Failed. stdout={e.stdout} stderr={e.stderr}")
        return json.dumps({"error": f"Whisper failed: {e.stderr}"})
    finally:
        if os.path.exists(temp_script):
            os.remove(temp_script)

def download_audio_ffmpeg(m3u8_url):
    """
    Use ffmpeg to download only audio from m3u8 as MP3 (no video).
    """
    uid = str(uuid.uuid4())
    audio_file = f"audio_{uid}.mp3"
    logging.info(f"[FFmpeg] Extracting audio → {audio_file}")

    cmd = [
        "ffmpeg",
        "-y",                 # overwrite if exists
        "-i", m3u8_url,       # input m3u8
        "-vn",                # no video
        "-acodec", "libmp3lame",  # convert AAC→MP3
        "-ab", "128k",        # bitrate
        audio_file
    ]

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        logging.info(f"[FFmpeg] Finished audio extraction: {audio_file}")
        return audio_file
    except subprocess.CalledProcessError as e:
        logging.error(f"[FFmpeg] Failed: {e.stderr}")
        return None



def extract_vtt_from_html_page(url):
    try:
        logging.info(f"Scanning HTML source for VTT: {url}")
        response = requests.get(url, timeout=10)
        vtt_matches = re.findall(r'https?://[^\s\'"]+\.vtt', response.text)
        if vtt_matches:
            full_vtt_url = vtt_matches[0]
            logging.info(f"Found VTT in HTML: {full_vtt_url}")

            head_resp = requests.head(full_vtt_url, timeout=5)
            if head_resp.status_code == 200:
                return full_vtt_url
            else:
                logging.warning(f"VTT exists but not downloadable (HTTP {head_resp.status_code})")
    except Exception as e:
        logging.error(f"HTML scan failed: {e}")
    return None

async def extract_vtt_with_playwright(url):
    """
    Launch Playwright, open the video, enable captions, and capture the .vtt URL.
    Returns the .vtt URL or None.
    """
    vtt_url = None
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()

        async def handle_response(response):
            nonlocal vtt_url
            if ".vtt" in response.url:
                vtt_url = response.url
                logging.info(f"[Playwright] Found VTT URL: {vtt_url}")

        page.on("response", handle_response)

        # Open page
        await page.goto(url, wait_until="networkidle")

        # Click play button if available
        try:
            await page.locator(".vjs-big-play-button").click(timeout=5000)
            logging.info("[Playwright] Clicked Play button.")
        except:
            logging.info("[Playwright] No Play button (maybe autoplay).")

        # Try to enable captions
        try:
            await page.locator("button.vjs-subs-caps-button").click(timeout=5000)
            await page.locator('.vjs-menu-item:has-text("CC1")').click(timeout=5000)
            logging.info("[Playwright] Enabled captions (CC1).")
        except:
            logging.info("[Playwright] No captions menu found.")

        # Let it run for requests to fire
        await page.wait_for_timeout(8000)
        await browser.close()
    return vtt_url

async def process_cablecast(page, url: str):
    """UI trigger for Cablecast (video.js) players."""
    print("  - Detected Cablecast platform. Executing trigger sequence...")

    try:
        await page.locator(".vjs-big-play-button").click(timeout=8000)
    except Exception:
        try:
            await page.locator(".vjs-play-control").click(timeout=8000)
        except Exception:
            pass

    await page.wait_for_timeout(500)

    try:
        await page.locator(".vjs-subs-caps-button, .vjs-captions-button").click(timeout=8000)
        english = page.locator(".vjs-menu-item:has-text('English')")
        if await english.count() > 0:
            await english.first.click(timeout=8000)
        else:
            unchecked = page.locator(".vjs-menu-item[aria-checked='false']")
            if await unchecked.count() > 0:
                await unchecked.first.click(timeout=8000)
    except Exception:
        pass




async def _stitch_vtt_from_m3u8(playlist_url: str) -> str:
    """
    Download a captions .m3u8 and stitch all .vtt segments into a single VTT text.
    Optimized for Cablecast: HTTP/2, pooled connections, bounded concurrency, retries.
    Returns the stitched VTT TEXT (not file).
    """
    limits = httpx.Limits(
        max_connections=CABLECAST_H2_MAX_CONN,
        max_keepalive_connections=CABLECAST_H2_MAX_KEEPALIVE,
    )
    timeout = httpx.Timeout(CABLECAST_FETCH_TIMEOUT)

    async with httpx.AsyncClient(http2=True, limits=limits, timeout=timeout) as client:
        # 1) Fetch playlist
        pl = await client.get(playlist_url)
        pl.raise_for_status()
        base = playlist_url.rsplit("/", 1)[0] + "/"

        # 2) Build absolute segment URLs (ignore #EXT* comment lines)
        seg_urls = []
        for line in pl.text.splitlines():
            ln = line.strip()
            if ln and not ln.startswith("#"):
                seg_urls.append(urljoin(base, ln))

        if not seg_urls:
            raise RuntimeError("Captions playlist contained no segments")

        # 3) Fetch segments with bounded concurrency + retries
        sem = asyncio.Semaphore(CABLECAST_H2_MAX_CONN)

        async def fetch_seg(idx: int, seg_url: str) -> tuple[int, str]:
            attempt = 0
            while True:
                attempt += 1
                try:
                    async with sem:
                        r = await client.get(seg_url)
                    if r.status_code != 200 or not r.text.strip():
                        raise httpx.HTTPError(f"bad status {r.status_code}")
                    return idx, r.text
                except Exception:
                    if attempt > CABLECAST_RETRIES:
                        return idx, ""
                    await asyncio.sleep(0.05 * attempt)

        tasks = [fetch_seg(i, u) for i, u in enumerate(seg_urls)]
        results = await asyncio.gather(*tasks)

    # 4) Reassemble in-order; skip empties
    results.sort(key=lambda t: t[0])
    chunks = [txt for _, txt in results if txt]

    if not chunks:
        raise RuntimeError("No caption segments could be downloaded")

    # 5) Prepend header and join
    stitched_vtt = "WEBVTT\n\n" + "\n\n".join(chunks) + "\n"
    return stitched_vtt



async def main():
    if len(sys.argv) != 2:
        print(json.dumps({"error": "URL missing"}))
        sys.exit(1)

    url = sys.argv[1].strip()
    logging.info(f"Starting transcript extraction for: {url}")

    if "cvtv.org" in url:
        logging.info("[Router] CVTV URL detected, using CVTV pipeline")
        transcript = await process_cvtv(url)
        print(transcript)
        sys.exit(0)

    if "cablecast.tv" in url:
        logging.info("[Router] Cablecast URL detected, using Cablecast pipeline")
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            await page.goto(url, wait_until="networkidle")
            transcript = await process_cablecast(page, url)
            await browser.close()
        print(transcript)
        sys.exit(0)

    # wait for either a .vtt payload or a captions.*.m3u8 URL
    try:
        kind, payload = await asyncio.wait_for(captions_future, timeout=15)

        if kind == "vtt":
            print("vtt is called")
            print(parse_vtt(payload))
            sys.exit(0)

        if kind == "m3u8":
            print("m3u8 is called")
            stitched_vtt_text = await _stitch_vtt_from_m3u8(payload)
            print(parse_vtt(stitched_vtt_text))
            sys.exit(0)

        raise ValueError("Unknown captions kind received")
    except Exception:
        pass

    # Step 1: Try YouTubeTranscriptApi first
    try:
        video_id = get_video_id(url)
        print("video id.....")
        print(video_id)
        ytt_api = YouTubeTranscriptApi()
        fetched = ytt_api.fetch(video_id)
        formatter = TextFormatter()
        text = formatter.format_transcript(fetched)

        print(json.dumps({"text": text}))
        sys.exit(0)
    except Exception as e:
        logging.warning(f"YouTubeTranscriptApi failed: {e}")

    # Step 2: Try subtitles using yt-dlp
    transcript = download_subtitles(url)

    try:
        parsed = json.loads(transcript)
        if "error" in parsed:
            logging.warning("Subtitles not found. Trying HTML page scan for .vtt...")
            vtt_url = extract_vtt_from_html_page(url)

            if vtt_url:
                logging.info(f"Retrying with direct VTT URL: {vtt_url}")
                transcript = download_vtt_and_process(vtt_url)
                parsed = json.loads(transcript)

        # Step 2.5: Try Playwright to capture VTT
        if "error" in parsed:
            logging.warning("Trying Playwright to capture VTT...")
            try:
                vtt_url = await extract_vtt_with_playwright(url)
                if vtt_url:
                    transcript = download_vtt_and_process(vtt_url)
                    parsed = json.loads(transcript)
            except Exception as e:
                logging.error(f"[Playwright] Failed: {e}")

        # Step 3: Fallback to Whisper if still failed
        if "error" in parsed:
            logging.warning("Falling back to Whisper (audio transcription)...")
            transcript = await process_cvtv(url)

        print(transcript)

    except json.JSONDecodeError:
        logging.error("Transcript output was not JSON — printing raw result.")
        print(transcript)


if __name__ == "__main__":
    asyncio.run(main())
