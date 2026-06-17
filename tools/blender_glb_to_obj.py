import argparse
import sys
from pathlib import Path

import bpy


def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()


def convert(glb_path, output_dir):
    glb_path = Path(glb_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(glb_path))

    for obj in bpy.context.scene.objects:
        obj.select_set(obj.type == 'MESH')
    bpy.context.view_layer.objects.active = next(
        (obj for obj in bpy.context.scene.objects if obj.type == 'MESH'), None)

    obj_path = output_dir / f'{glb_path.stem}.obj'
    try:
        bpy.ops.wm.obj_export(
            filepath=str(obj_path),
            export_selected_objects=True,
            export_materials=True,
            export_uv=True,
            export_normals=True,
            path_mode='COPY',
        )
    except AttributeError:
        bpy.ops.export_scene.obj(
            filepath=str(obj_path),
            use_selection=True,
            use_materials=True,
            use_uvs=True,
            use_normals=True,
            path_mode='COPY',
        )

    print(f'Exported OBJ: {obj_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output-dir', required=True)
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)
    convert(args.input, args.output_dir)


if __name__ == '__main__':
    main()
