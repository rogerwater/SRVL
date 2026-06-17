import argparse
import sys
from pathlib import Path

import bpy


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def import_asset(asset_path):
    suffix = asset_path.suffix.lower()
    if suffix in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(asset_path))
        return
    if suffix != ".obj":
        raise ValueError(f"Unsupported input format: {asset_path.suffix}")
    try:
        bpy.ops.wm.obj_import(filepath=str(asset_path))
    except AttributeError:
        bpy.ops.import_scene.obj(filepath=str(asset_path))


def join_meshes():
    mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not mesh_objects:
        raise RuntimeError("No mesh objects were imported.")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in mesh_objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objects[0]
    if len(mesh_objects) > 1:
        bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def create_uv(obj):
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="BakedUV")
    obj.data.uv_layers.active = obj.data.uv_layers[0]

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(
        angle_limit=1.15192,
        island_margin=0.003,
        area_weight=0.0,
        correct_aspect=True,
        scale_to_bounds=True,
    )
    bpy.ops.object.mode_set(mode="OBJECT")


def add_bake_targets(obj, image):
    for material in obj.data.materials:
        if material is None:
            continue
        material.use_nodes = True
        nodes = material.node_tree.nodes
        image_node = nodes.new(type="ShaderNodeTexImage")
        image_node.image = image
        nodes.active = image_node


def bake_diffuse(obj, texture_path, size):
    texture_path.parent.mkdir(parents=True, exist_ok=True)
    image = bpy.data.images.new(texture_path.stem, width=size, height=size)
    add_bake_targets(obj, image)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, margin=4)

    image.filepath_raw = str(texture_path)
    image.file_format = "PNG"
    image.save()


def replace_material_with_texture(obj, texture_path):
    obj.data.materials.clear()
    material = bpy.data.materials.new(f"{texture_path.stem}_material")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    tex = nodes.new(type="ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(texture_path))
    material.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    obj.data.materials.append(material)


def export_obj(obj, output_obj):
    output_obj.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.obj_export(
        filepath=str(output_obj),
        export_selected_objects=True,
        export_materials=True,
        export_colors=False,
        export_uv=True,
        export_normals=True,
        export_triangulated_mesh=True,
        path_mode="RELATIVE",
    )


def bake(input_obj, output_obj, texture_path, size):
    input_obj = Path(input_obj).resolve()
    output_obj = Path(output_obj).resolve()
    texture_path = Path(texture_path).resolve()

    clear_scene()
    import_asset(input_obj)
    obj = join_meshes()
    create_uv(obj)
    bake_diffuse(obj, texture_path, size)
    replace_material_with_texture(obj, texture_path)
    export_obj(obj, output_obj)
    print(f"Exported textured OBJ: {output_obj}")
    print(f"Exported baked texture: {texture_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Bake OBJ/MTL or GLB/GLTF diffuse materials to a UV texture and export a textured OBJ."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--texture", required=True)
    parser.add_argument("--size", type=int, default=2048)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)
    bake(args.input, args.output, args.texture, args.size)


if __name__ == "__main__":
    main()
