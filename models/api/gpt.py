'''
API wrapper for GPT models
'''
import os
import sys
import time 
import random
from loguru import logger
from datetime import datetime
import openai

# more MAX_RETRIES and TIMEOUT for gemini-2.5-pro
MAX_RETRIES = int(os.environ.get("GPT_API_MAX_RETRIES", 10))
TIMEOUT = int(os.environ.get("GPT_API_TIMEOUT", 300))
MODEL_VERSIONS = {
    "gpt4o": "gpt-4o-2024-11-20",
    "gpt4o-v2": "gpt-4o-2024-11-20",
    "gpt4o-v3": "gpt-4o-2024-11-20",
    "gpt4o-mini": "gpt-4o-mini-2024-07-18",
    "gpt-o3": "o3-2025-04-16",
    "gemini-2.5-pro": "gemini-2.5-pro",
    "gemini-3-pro": "gemini-3-pro-preview-new",
    "gemini-3-flash": "gemini-3-flash-preview",
    "gpt5": "gpt-5-2025-08-07",
    "gpt5.2": "gpt-5.2-2025-12-11",
    "gemini-3-pro-priority": "gemini-3-pro-preview-new-priority",
    "seed1.6v": "Doubao-Seed-1.6-vision",
    "openai_qwen2.5-vl-32b-instruct": "openai_qwen2.5-vl-32b-instruct",
    "openai_qwen3-vl-32b-instruct": "openai_qwen3-vl-32b-instruct",
    "gpt5.4": "gpt-5.4-2026-03-05"
    # "gpt-o3": "o3-2025-04-16"
}

RateLimitError = openai.RateLimitError
TimeoutError = openai.APITimeoutError

def _redact_secret(value):
    text = str(value or "")
    if len(text) <= 8:
        return "***"
    return f"{text[:4]}...{text[-4:]}"


def _required_env(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set.")
    return value


def _gateway_url(path):
    base_url = _required_env("BASE_URL").rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        base_url = f"https://{base_url}"
    return f"{base_url}{path}"


def _endpoint_path(env_name: str, default: str) -> str:
    path = os.environ.get(env_name, default).strip() or default
    if not path.startswith("/"):
        path = f"/{path}"
    return path


def extract_text_from_response(model_name, resp):
    if hasattr(resp, "model_dump"):
        resp = resp.model_dump()
    if not isinstance(resp, dict):
        raise TypeError(f"Response must be a dict-like payload, got: {type(resp).__name__}")

    if "gpt" in model_name:
        output = resp.get("output")
        if isinstance(output, list) and output:
            for item in reversed(output):
                content = item.get("content")
                if not isinstance(content, list):
                    continue
                for candidate in content:
                    if isinstance(candidate, dict) and "text" in candidate:
                        return str(candidate["text"])
        output_text = resp.get("output_text")
        if isinstance(output_text, str):
            return output_text
        return ""

    if "gemini" in model_name or "seed" in model_name or "openai_qwen" in model_name:
        choices = resp.get("choices")
        if isinstance(choices, list) and choices:
            message = choices[0].get("message", {})
            if isinstance(message, dict):
                content = message.get("content", "")
                return str(content)
        return ""

    raise NotImplementedError(f"Unsupported response extractor for model_name={model_name!r}")

class GPT():
    def __init__(self, temp=0.5, max_token=2048, credential_name="default", model_version="gpt4o", json_mode=False):
        # Get API Key
        del credential_name
        self.credential_name = "API_KEY"
        api_key = _required_env("API_KEY")
        if "gemini" in model_version:
            base_url = _gateway_url(_endpoint_path("API_CHAT_PATH", "/chat/completions"))
            api_version = "2024-03-01-preview"
        elif "gpt" in model_version:
            base_url = _gateway_url(_endpoint_path("API_RESPONSES_PATH", "/responses"))
            api_version = "2024-03-01-preview"
        elif "seed" in model_version:
            base_url = _gateway_url(_endpoint_path("API_CHAT_PATH", "/chat/completions"))
            api_version = "2024-02-15-preview"
        else:
            base_url = _gateway_url(_endpoint_path("API_CHAT_PATH", "/chat/completions"))
            api_version = "2024-03-01-preview"
        print(f"Calling {model_version} with API_KEY: {_redact_secret(api_key)} and {base_url}")
        self.model_version = model_version

        # Initialize Model
        deployment_name = MODEL_VERSIONS[model_version]
        self.model = openai.AzureOpenAI(
            azure_endpoint=base_url,
            api_version=api_version,
            api_key=api_key,
            timeout=TIMEOUT,
            max_retries=0,
        )
        self.model_kwargs = {
            "model": deployment_name,
            ("max_tokens" if ("gemini" in model_version or "seed" in model_version) else "max_output_tokens"): max_token,
        }
        if "gpt-o3" not in model_version and "gpt5" not in model_version:
            self.model_kwargs["temperature"] = temp
        if json_mode:
            self.model_kwargs["response_format"] = {"type": "json_object"}

    def extract_from_resp(self, resp):
        return extract_text_from_response(self.model_version, resp)

    def __call__(self, messages, **kwargs):
        kwargs = {**self.model_kwargs, **kwargs} # merge kwargs
        # print(messages)
        # print(kwargs)
        if "gpt" in self.model_version:
            response_format = kwargs.pop("response_format", None)
            if response_format is not None:
                text_cfg = kwargs.pop("text", {}) or {}
                text_cfg["format"] = response_format
                kwargs["text"] = text_cfg
            response = self.model.responses.create(
                input=messages,
                **kwargs
            )
        else:
            if "max_output_tokens" in kwargs:
                tmp = kwargs.pop("max_output_tokens")
                kwargs["max_tokens"] = tmp
            response = self.model.chat.completions.create(
                messages=messages,
                **kwargs,
            )
        # print(response.model_dump())
        return response.model_dump()

class GPT4(GPT):
    ''' Legacy class, same as GPT '''
    def __init__(self, *args, model_version="gpt4", **kwargs):
        super().__init__(*args, model_version=model_version, **kwargs)


class GPT4V(GPT):
    ''' Legacy class, same as GPT '''
    def __init__(self, *args, model_version="gptv", **kwargs):
        super().__init__(*args, model_version=model_version, **kwargs)


class MultiGPTModelPool:
    '''Create a pool of GPT clients backed by the single API_KEY environment variable.'''
    def __init__(self, *args, credential_name="default", **kwargs):
        if isinstance(credential_name, str):
            credential_name = [credential_name]
        self.gpt_models = [GPT(*args, credential_name=k, **kwargs) for k in credential_name]
        self.next() # random assign api key

    def next(self):
        random.seed(time.time())
        self.idx = random.randint(0, len(self.gpt_models) - 1)
        return self.gpt_models[self.idx]

    def __call__(self, *args, **kwargs):
        for attempt in range(MAX_RETRIES):
            try:
                gpt_model = self.gpt_models[self.idx]
                return gpt_model(*args, **kwargs)
            except Exception as e:
                if attempt == MAX_RETRIES - 1:
                    print(f"Failed to call GPT after {MAX_RETRIES} attempts: {e}")
                    raise e
                elif isinstance(e, RateLimitError):
                    # switch to next model when error occurs
                    print(f"[{os.getpid()}][{gpt_model.credential_name} {datetime.now()}]", e.message)
                    self.next()
                    time.sleep(10)
                    continue
                elif isinstance(e, TimeoutError):
                    continue
                else:
                    raise(e)
