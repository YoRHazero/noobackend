from typing import Annotated
from fastapi import Depends, Request
from jwstnoobfriend.navigation import FileBox
from app.config import EnvironmentSettings


def get_settings(request: Request) -> EnvironmentSettings:
    return request.app.state.settings


settingDep = Annotated[EnvironmentSettings, Depends(get_settings)]


def get_clear_box(request: Request) -> FileBox:
    return request.app.state.clear_box


clearBoxDep = Annotated[FileBox, Depends(get_clear_box)]


def get_grism_box(request: Request) -> FileBox:
    return request.app.state.grism_box


grismBoxDep = Annotated[FileBox, Depends(get_grism_box)]


def get_box_group(request: Request) -> dict[int, FileBox]:
    return request.app.state.box_group


groupBoxDep = Annotated[dict[int, FileBox], Depends(get_box_group)]
