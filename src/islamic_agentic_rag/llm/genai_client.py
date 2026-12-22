from google import genai
from google.genai.types import GenerateContentResponse
import logging
from langchain_core.messages import AnyMessage

logger = logging.getLogger(__name__)

class GenAIClient:
    def __init__(self,model_name:str,api_key:str):
        self.model_name = model_name
        self.client = genai.Client(api_key=api_key)

    async def generate(self , user_message :str) -> GenerateContentResponse:
        try:
            response = await self.client.aio.models.generate_content(
                model=self.model_name,
                contents=user_message
            )

            return response
        except Exception :
            logger.exception(
                "Error Generating Content"
            )
            raise

    def close(self):
        self.client.close()


