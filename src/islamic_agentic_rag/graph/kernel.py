class Kernel:
    def __init__(self,graph)->None:
        self.graph = graph


    async def run(self,input_state , context):
        return await self.graph.ainvoke(
            input=input_state,
            context=context
        )