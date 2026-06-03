"""
YouTube Video Summarizer using Claude API.

Usage:
    python youtube_summarizer.py <youtube_url> [<youtube_url2> ...]

Fetches transcripts via youtube_transcript_api and summarizes them using
Claude with prompt caching for efficiency across multiple videos.
"""

import re
import sys

import anthropic
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

SYSTEM_PROMPT = """You are an expert at summarizing YouTube video content clearly and concisely.

When given a video transcript, respond with a structured summary in this exact format:

## Topic
A concise title describing what the video covers.

## Key Points
- Point 1
- Point 2
- Point 3
(3–5 bullet points capturing the most important ideas)

## Summary
Two or three paragraphs giving a thorough overview of the content, context, and conclusions.

## Notable Quotes
One or two direct quotes from the transcript that are especially memorable or illustrative.
(If the transcript has no quotable moments, write "None.")

Be informative, accurate, and well-organized. Do not editorialize beyond what is in the transcript."""


def extract_video_id(url: str) -> str | None:
    """Return the 11-character YouTube video ID from a URL, or None."""
    patterns = [
        r"(?:v=|/)([0-9A-Za-z_-]{11})(?:[&?/]|$)",
        r"(?:embed/)([0-9A-Za-z_-]{11})",
        r"(?:youtu\.be/)([0-9A-Za-z_-]{11})",
        r"(?:shorts/)([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def fetch_transcript(video_id: str) -> str:
    """Fetch and join the transcript for a YouTube video."""
    entries = YouTubeTranscriptApi.get_transcript(video_id)
    return " ".join(entry["text"] for entry in entries)


def summarize(client: anthropic.Anthropic, url: str, transcript: str) -> None:
    """Stream a structured summary for a single video and print it."""
    print(f"\n{'=' * 64}")
    print(f"  {url}")
    print("=" * 64)

    with client.messages.stream(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        thinking={"type": "adaptive"},
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                # Cache the stable system prompt so repeated calls are cheaper.
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[
            {
                "role": "user",
                "content": (
                    f"Summarize this YouTube video transcript.\n"
                    f"URL: {url}\n\n"
                    f"Transcript:\n{transcript}"
                ),
            }
        ],
    ) as stream:
        for chunk in stream.text_stream:
            print(chunk, end="", flush=True)

    final = stream.get_final_message()
    u = final.usage
    print(
        f"\n\n[tokens — input: {u.input_tokens}  "
        f"cache write: {u.cache_creation_input_tokens}  "
        f"cache read: {u.cache_read_input_tokens}  "
        f"output: {u.output_tokens}]"
    )


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python youtube_summarizer.py <youtube_url> [<youtube_url2> ...]")
        sys.exit(1)

    urls = sys.argv[1:]
    client = anthropic.Anthropic()

    for url in urls:
        video_id = extract_video_id(url)
        if not video_id:
            print(f"[skip] Could not parse a video ID from: {url}")
            continue

        print(f"Fetching transcript for video {video_id} …", end=" ", flush=True)
        try:
            transcript = fetch_transcript(video_id)
        except TranscriptsDisabled:
            print(f"\n[skip] Transcripts are disabled for {url}")
            continue
        except NoTranscriptFound:
            print(f"\n[skip] No transcript found for {url}")
            continue
        except VideoUnavailable:
            print(f"\n[skip] Video unavailable: {url}")
            continue
        except Exception as exc:
            print(f"\n[error] {exc}")
            continue

        word_count = len(transcript.split())
        print(f"done ({word_count:,} words).")

        try:
            summarize(client, url, transcript)
        except anthropic.APIError as exc:
            print(f"[error] Claude API error for {url}: {exc}")


if __name__ == "__main__":
    main()
