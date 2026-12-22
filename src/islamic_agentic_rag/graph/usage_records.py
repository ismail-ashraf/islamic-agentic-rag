from pydantic import BaseModel

class UsageRecord(BaseModel):
    input_tokens : int
    output_tokens : int

    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens