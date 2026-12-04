"""Blender worker: unchanged captured armature plus skinned facial shape keys."""
import json
from pathlib import Path
import sys
import bpy
import numpy as np


def run(work):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(work/'source.fbx'),anim_offset=0,
        automatic_bone_orientation=False,use_prepost_rot=True,ignore_leaf_bones=False)
    rigs=[obj for obj in bpy.context.scene.objects if obj.type=='ARMATURE']
    if len(rigs)!=1:raise ValueError('Expected one captured armature.')
    arm=rigs[0];scene=bpy.context.scene
    data=np.load(work/'face.npz');info=json.loads((work/'face.json').read_text())
    if arm.animation_data is None or arm.animation_data.action is None:raise ValueError('Captured armature animation is missing.')
    first,last=arm.animation_data.action.frame_range
    if round(last-first)+1!=len(data['coefficients']):raise ValueError('Facial and skeletal frame counts differ.')
    scene.frame_start=round(first);scene.frame_end=round(last);scene.frame_set(scene.frame_start)
    names=info['bones'];bind=[];pose=[]
    for name in names:
        bind.append(np.asarray(arm.matrix_world@arm.data.bones[name].matrix_local))
        pose.append(np.asarray(arm.matrix_world@arm.pose.bones[name].matrix))
    blend=np.einsum('vj,jab->vab',data['weights'],np.asarray(pose)@np.linalg.inv(np.asarray(bind)))
    inverse=np.linalg.inv(blend)
    def xyz(value):return np.stack((value[...,0],-value[...,2],value[...,1]),axis=-1)
    neutral=np.einsum('vij,vj->vi',inverse[:,:3,:3],xyz(data['neutral']))+inverse[:,:3,3]
    shapes=np.einsum('vij,kvj->kvi',inverse[:,:3,:3],xyz(data['shapes']))
    mesh=bpy.data.meshes.new('RGBMoCapFaceMesh');mesh.from_pydata(neutral.tolist(),[],data['faces'].tolist());mesh.update()
    obj=bpy.data.objects.new('RGBMoCapFacialRig',mesh);scene.collection.objects.link(obj)
    for polygon in mesh.polygons:polygon.use_smooth=True
    material=bpy.data.materials.new('RGBMoCap');material.diffuse_color=(.55,.55,.55,1);mesh.materials.append(material)
    for j,name in enumerate(names):
        group=obj.vertex_groups.new(name=name)
        for vertex in np.flatnonzero(data['weights'][:,j]>1e-6):group.add([int(vertex)],float(data['weights'][vertex,j]),'REPLACE')
    modifier=obj.modifiers.new('Body and fingers','ARMATURE');modifier.object=arm;modifier.use_deform_preserve_volume=False
    obj.shape_key_add(name='Basis')
    for name,delta in zip(info['shapes'],shapes):
        key=obj.shape_key_add(name=name);key.slider_min=0 if name in info['shapes'][:3] else -3;key.slider_max=1 if name in info['shapes'][:3] else 3
        key.data.foreach_set('co',(neutral+delta).ravel())
    for j,key in enumerate(mesh.shape_keys.key_blocks[1:]):
        for frame,value in enumerate(data['coefficients'][:,j],scene.frame_start):
            key.value=float(value);key.keyframe_insert(data_path='value',frame=frame)
    for curve in mesh.shape_keys.animation_data.action.fcurves:
        for point in curve.keyframe_points:point.interpolation='LINEAR'
    bpy.ops.object.select_all(action='DESELECT');arm.select_set(True);obj.select_set(True);bpy.context.view_layer.objects.active=arm
    scene.frame_set(scene.frame_start)
    bpy.ops.wm.save_as_mainfile(filepath=str(work/'facial.blend'))
    result=bpy.ops.export_scene.fbx(filepath=str(work/'facial.fbx'),use_selection=True,object_types={'ARMATURE','MESH'},
        use_mesh_modifiers=False,axis_forward='-Z',axis_up='Y',add_leaf_bones=False,bake_anim=True,
        bake_anim_use_all_bones=True,bake_anim_use_all_actions=False,bake_anim_use_nla_strips=False,
        bake_anim_step=1,bake_anim_simplify_factor=0)
    if result!={'FINISHED'}:raise RuntimeError('Facial FBX export failed.')


if __name__=='__main__':run(Path(sys.argv[sys.argv.index('--')+1]))
