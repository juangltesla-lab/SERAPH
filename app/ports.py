from typing import Protocol


class Movimiento(Protocol):
    async def solicitar_pose(self, articulaciones: dict[str, float]) -> None: ...


class Iniciativa(Protocol):
    async def proponer(self, contexto: str) -> str | None: ...

