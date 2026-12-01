from comfy_api.latest import ComfyExtension
from .nodes import PLaMoTranslate

WEB_DIRECTORY = "./web"


class PLaMoExtension(ComfyExtension):
    async def get_node_list(self):
        return [PLaMoTranslate]


async def comfy_entrypoint():
    return PLaMoExtension()
