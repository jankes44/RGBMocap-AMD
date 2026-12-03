"""Dispatch native result formats without confusing their skeleton semantics."""
from . import gemx_result, instant_result


def module(project):
    return instant_result if instant_result.is_project(project) else gemx_result


def is_project(project):
    return instant_result.is_project(project) or gemx_result.is_project(project)


def open_preview(result, cancelled):
    return module(result.project).open_preview(result,cancelled)


def write(path,row,*args,**kwargs):
    if instant_result.is_project(row['project']):
        from .instant_skeleton_export import write as export
    else:
        from .gemx_skeleton_export import write as export
    return export(path,row,*args,**kwargs)
