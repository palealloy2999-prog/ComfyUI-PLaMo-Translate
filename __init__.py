from comfy_api.latest import ComfyExtension
from .nodes import PLaMoTranslate, PLaMoGlossaryFile

WEB_DIRECTORY = "./web"


class PLaMoExtension(ComfyExtension):
    async def get_node_list(self):
        return [PLaMoTranslate, PLaMoGlossaryFile]


async def comfy_entrypoint():
    return PLaMoExtension()
