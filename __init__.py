from comfy_api.latest import ComfyExtension
from .nodes import PLaMoTranslate, PLaMoGlossaryFile, PLaMoGlossaryEditor

WEB_DIRECTORY = "./web"


class PLaMoExtension(ComfyExtension):
    async def get_node_list(self):
        return [PLaMoTranslate, PLaMoGlossaryFile, PLaMoGlossaryEditor]


async def comfy_entrypoint():
    from .editor import register_routes
    register_routes()
    return PLaMoExtension()
