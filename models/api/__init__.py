import os
import sys
import time
from datetime import datetime
import  random
import models.api.gpt as gpt
# import models.api.seed_vlm as seed_vlm

MAX_RETRIES = int(os.environ.get("GPT_API_MAX_RETRIES", 5))

class MultiClientPool:
    '''Create a pool of model clients backed by API_KEY.'''
    def __init__(self, *args, credential_name="default", model_version="gpt4o", **kwargs):
        if isinstance(credential_name, str):
            credential_name = [credential_name]
        if model_version in gpt.MODEL_VERSIONS:
            self.client_api = gpt
            self.clients = [gpt.GPT(*args, credential_name=k, **kwargs) for k in credential_name]
        # elif model_version in seed_vlm.MODEL_VERSIONS:
        #     self.client_api = seed_vlm
        #     self.clients = [seed_vlm.SeedVLM(*args, credential_name=k, **kwargs) for k in credential_name]
        else:
            raise ValueError(f"Unknown model version: {model_version}")
        self.next() # random assign api key

    def next(self):
        random.seed(time.time())
        self.idx = random.randint(0, len(self.clients) - 1)
        return self.clients[self.idx]

    def __call__(self, *args, **kwargs):
        for attempt in range(MAX_RETRIES):
            try:
                gpt_model = self.clients[self.idx]
                return gpt_model(*args, **kwargs)
            except Exception as e:
                if attempt == MAX_RETRIES - 1:
                    print(f"Failed to call GPT after {MAX_RETRIES} attempts: {e}")
                    raise e
                elif isinstance(e, self.client_api.RateLimitError):
                    # switch to next model when error occurs
                    print(f"[{os.getpid()}][{gpt_model.credential_name} {datetime.now()}]", e.message)
                    self.next()
                    time.sleep(10)
                    continue
                elif isinstance(e, self.client_api.TimeoutError):
                    continue
                else:
                    raise(e)
