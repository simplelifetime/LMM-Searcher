# Copyright (c) 2025 MiroMind
# This source code is licensed under the MIT License.

"""
Video MCP Server — powered by Qwen-Omni (DashScope).

Provides three tools:
1. video_description_and_transcription  — visual description + audio transcription
2. video_temporal_locate                — locate relevant time segments by query
3. video_question_answering             — answer questions about video content

API reference: https://help.aliyun.com/zh/model-studio/user-guide/qwen-omni
"""

import asyncio
import base64
import logging
import os

from fastmcp import FastMCP
from openai import OpenAI

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Environment variables
# ---------------------------------------------------------------------------
OMNI_API_KEY = os.environ.get("OMNI_API_KEY", "")
OMNI_BASE_URL = os.environ.get(
    "OMNI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
)
OMNI_MODEL = os.environ.get("OMNI_MODEL", "qwen3.5-omni-plus")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

MAX_RETRIES = 3

mcp = FastMCP("video-mcp-server")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _encode_video_base64(video_path: str) -> str:
    """Read a local video file and return its base64 encoded string."""
    with open(video_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _is_valid_video_extension(path: str) -> bool:
    _, ext = os.path.splitext(path)
    return ext.lower() in VIDEO_EXTENSIONS


def _build_video_content(video_path_or_url: str) -> list[dict]:
    """Build the content block for a video input.

    For local files: base64 encode via data URI.
    For URLs: pass the URL directly.
    """
    if os.path.exists(video_path_or_url):
        b64 = _encode_video_base64(video_path_or_url)
        return [
            {
                "type": "video_url",
                "video_url": {"url": f"data:;base64,{b64}"},
            },
        ]
    elif video_path_or_url.startswith(("http://", "https://")):
        return [
            {
                "type": "video_url",
                "video_url": {"url": video_path_or_url},
            },
        ]
    else:
        raise ValueError(
            f"Invalid input: not a local file or URL: {video_path_or_url}"
        )


def _stream_collect(completion) -> str:
    """Collect the full text from a streamed Qwen-Omni response."""
    full_text = ""
    for chunk in completion:
        if chunk.choices and chunk.choices[0].delta.content:
            full_text += chunk.choices[0].delta.content
    return full_text


def _validate_input(video_path_or_url: str) -> str | None:
    """Return an error message if input is invalid, else None."""
    if "home/user" in video_path_or_url:
        return "[ERROR]: This tool cannot access sandbox files. Please use the local path provided by the original instruction."
    if os.path.exists(video_path_or_url):
        if not _is_valid_video_extension(video_path_or_url):
            return f"[ERROR]: Unsupported video format. Supported: {', '.join(sorted(VIDEO_EXTENSIONS))}"
        if os.path.getsize(video_path_or_url) == 0:
            return "[ERROR]: Video file is empty."
    elif not video_path_or_url.startswith(("http://", "https://")):
        return "[ERROR]: Input must be a local file path or a URL starting with http:// or https://"
    return None


async def _call_omni(messages: list[dict]) -> str:
    """Call Qwen-Omni with retry logic and return the text response."""
    retry = 0
    last_error = None

    while retry < MAX_RETRIES:
        try:
            client = OpenAI(api_key=OMNI_API_KEY, base_url=OMNI_BASE_URL)
            completion = client.chat.completions.create(
                model=OMNI_MODEL,
                messages=messages,
                modalities=["text"],
                stream=True,
                stream_options={"include_usage": True},
            )
            return _stream_collect(completion)
        except Exception as e:
            last_error = e
            retry += 1
            logger.warning(
                f"Qwen-Omni API call failed (attempt {retry}/{MAX_RETRIES}): {e}"
            )
            if retry < MAX_RETRIES:
                await asyncio.sleep(5 * (2 ** (retry - 1)))

    return f"[ERROR]: Qwen-Omni API call failed after {MAX_RETRIES} retries: {last_error}"


# ---------------------------------------------------------------------------
# Tool 1: Video Description + Audio Transcription
# ---------------------------------------------------------------------------
@mcp.tool()
async def video_description_and_transcription(video_path_or_url: str) -> str:
    """Get a detailed visual description and full audio transcription of a video using Qwen-Omni.

    This tool simultaneously analyzes both the visual and audio content of a video.
    It returns:
    1. A step-by-step visual description (objects, people, actions, text on screen)
    2. A complete transcription of speech and description of other audio (music, sounds)

    Args:
        video_path_or_url: The local path of the video file or its URL. Supports mp4, mov, avi, mkv, webm.

    Returns:
        A detailed description and transcription of the video content.
    """
    err = _validate_input(video_path_or_url)
    if err:
        return err

    try:
        video_content = _build_video_content(video_path_or_url)
    except ValueError as e:
        return f"[ERROR]: {e}"
    except FileNotFoundError:
        return f"[ERROR]: File not found: {video_path_or_url}"
    except PermissionError:
        return f"[ERROR]: Permission denied when reading file: {video_path_or_url}"
    except Exception as e:
        return f"[ERROR]: Failed to encode video: {e}"

    messages = [
        {
            "role": "user",
            "content": video_content
            + [
                {
                    "type": "text",
                    "text": (
                        "Please analyze this video and provide:\n"
                        "1. **Visual Description**: A detailed step-by-step description of what happens visually, "
                        "including key objects, people, actions, scenes, and any visible text.\n"
                        "2. **Audio Transcription**: A complete word-by-word transcription of all speech in the video. "
                        "If there is no speech, describe the audio (music, sound effects, ambient sounds, etc.)."
                    ),
                }
            ],
        }
    ]

    return await _call_omni(messages)


# ---------------------------------------------------------------------------
# Tool 2: Video Temporal Locate
# ---------------------------------------------------------------------------
@mcp.tool()
async def video_temporal_locate(video_path_or_url: str, query: str) -> str:
    """Locate the most relevant time segments in a video based on a query using Qwen-Omni.

    Given a natural language query, this tool identifies the time segments in the video
    that are most relevant. It returns timestamps and explanations for each identified segment.

    Args:
        video_path_or_url: The local path of the video file or its URL. Supports mp4, mov, avi, mkv, webm.
        query: The query describing what to look for in the video (e.g., "the moment when the cat jumps").

    Returns:
        A list of relevant time segments with start/end timestamps and reasons for relevance.
    """
    err = _validate_input(video_path_or_url)
    if err:
        return err

    try:
        video_content = _build_video_content(video_path_or_url)
    except ValueError as e:
        return f"[ERROR]: {e}"
    except FileNotFoundError:
        return f"[ERROR]: File not found: {video_path_or_url}"
    except PermissionError:
        return f"[ERROR]: Permission denied when reading file: {video_path_or_url}"
    except Exception as e:
        return f"[ERROR]: Failed to encode video: {e}"

    messages = [
        {
            "role": "user",
            "content": video_content
            + [
                {
                    "type": "text",
                    "text": (
                        f"Query: {query}\n\n"
                        "Based on this query, identify the most relevant time segment(s) in the video. "
                        "For each segment, provide:\n"
                        "- start_time: <seconds from the beginning of the video>\n"
                        "- end_time: <seconds from the beginning of the video>\n"
                        "- description: <what is happening in this segment>\n"
                        "- relevance: <why this segment is relevant to the query>\n\n"
                        "If you can identify multiple relevant segments, list all of them in chronological order."
                    ),
                }
            ],
        }
    ]

    return await _call_omni(messages)


# ---------------------------------------------------------------------------
# Tool 3: Video Question Answering
# ---------------------------------------------------------------------------
@mcp.tool()
async def video_question_answering(video_path_or_url: str, question: str) -> str:
    """Answer a question about a video using Qwen-Omni, understanding both visual and audio content.

    This tool can answer questions that require understanding both the visual and audio
    content of a video. It processes the full multimodal content (frames + audio track).

    Args:
        video_path_or_url: The local path of the video file or its URL. Supports mp4, mov, avi, mkv, webm.
        question: The question to answer about the video.

    Returns:
        The answer to the question based on the video content.
    """
    err = _validate_input(video_path_or_url)
    if err:
        return err

    try:
        video_content = _build_video_content(video_path_or_url)
    except ValueError as e:
        return f"[ERROR]: {e}"
    except FileNotFoundError:
        return f"[ERROR]: File not found: {video_path_or_url}"
    except PermissionError:
        return f"[ERROR]: Permission denied when reading file: {video_path_or_url}"
    except Exception as e:
        return f"[ERROR]: Failed to encode video: {e}"

    messages = [
        {
            "role": "user",
            "content": video_content
            + [
                {
                    "type": "text",
                    "text": question,
                }
            ],
        }
    ]

    return await _call_omni(messages)


if __name__ == "__main__":
    mcp.run(transport="stdio")
