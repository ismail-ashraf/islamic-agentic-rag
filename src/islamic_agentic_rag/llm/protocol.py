from typing import Protocol

class LlmProtocol(Protocol):
    async def generate(self,user_message:str):
        ...

    def close(self):
        ...