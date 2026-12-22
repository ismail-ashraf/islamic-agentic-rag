from docx import Document
import logging
from islamic_agentic_rag.config.configrations import settings

logger = logging.getLogger(__name__)

class DocumentLoader:
    def load_docx (self,file_path:str):
        try:
            document = Document(file_path)

            if not document.paragraphs:
                raise ValueError("No paragraphs found")

            paragraphs = []
            for paragraph in document.paragraphs:
                text = paragraph.text.strip()

                if text :
                    paragraphs.append(text)

            # print(paragraphs)
            return paragraphs

        except Exception:
            logger.exception("Error loading docx file")
            raise


#
# document = DocumentLoader()
# paragraphs = document.load_docx(settings.DATA_FILE_PATH)
#
# print(paragraphs[0].text)

# فقرة برقم معين (مثلاً رقم 15)
# print(paragraphs[15])
#
# # آخر فقرة
# print(paragraphs[-1])
#

