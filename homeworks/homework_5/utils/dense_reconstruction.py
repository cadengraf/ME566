"""Dense stereo point clouds and partial measured surfaces, without file exports.

Surfaces are depth-map triangles, not a fitted bottle, convex hull or invented
watertight mesh. Disconnected sparse maps retain independent coordinates/scale.
"""
import base64
import io

import cv2
import numpy as np
from PIL import Image, ImageDraw
from IPython.display import HTML, display

from .point_tracking import PointTracker


class DenseReconstruction:
    def __init__(self, sparse_reconstruction):
        self.sparse = sparse_reconstruction
        self.K = sparse_reconstruction.camera_matrix
        self.distortion = sparse_reconstruction.dist_coeffs

    def stereo_depth(self, image1, image2, mask1, mask2, rotation, translation,
                     consistency_px=1.0, appearance_error=25.0):
        """Rectify, SGBM-match both directions, and verify dense disparities.

        Output XYZ is in the first RECTIFIED camera frame. Original image colors
        are remapped to that frame. No missing depths are inpainted.
        """
        if image1.shape != image2.shape:
            raise ValueError("Stereo images must have matching dimensions.")
        height, width = image1.shape[:2]
        translation = np.asarray(translation, dtype=np.float64).reshape(3, 1)
        if np.linalg.norm(translation) < 1e-8:
            raise ValueError("Dense stereo needs a nonzero camera baseline.")
        rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
            self.K, self.distortion, self.K, self.distortion, (width, height),
            rotation, translation, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
        )
        images, masks = [], []
        for image, mask, R, P in zip([image1,image2], [mask1,mask2], [R1,R2], [P1,P2]):
            mx, my = cv2.initUndistortRectifyMap(
                self.K, self.distortion, R, P, (width,height), cv2.CV_32FC1)
            images.append(cv2.remap(image, mx, my, cv2.INTER_LINEAR))
            masks.append(cv2.remap(mask, mx, my, cv2.INTER_NEAREST))
        vertical = abs(P2[1,3]) > abs(P2[0,3])
        if vertical:
            images = [image.transpose(1,0,2) for image in images]
            masks = [mask.T for mask in masks]
        matching_width = images[0].shape[1]
        disparity_count = min(128, max(16, (matching_width//2//16)*16))
        axis = 1 if vertical else 0
        minimum = 0 if P2[axis,3] < 0 else -disparity_count
        padding = disparity_count+16
        left, right = [cv2.copyMakeBorder(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),
                       0,0,padding,padding,cv2.BORDER_CONSTANT) for im in images]
        def matcher(min_disparity):
            return cv2.StereoSGBM_create(
                minDisparity=min_disparity, numDisparities=disparity_count,
                blockSize=5, P1=8*25, P2=32*25, disp12MaxDiff=1,
                uniquenessRatio=10, speckleWindowSize=80, speckleRange=2,
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        forward = matcher(minimum).compute(left,right).astype(np.float32)/16
        reverse_minimum = -minimum-disparity_count+1
        backward = matcher(reverse_minimum).compute(right,left).astype(np.float32)/16
        disparity = forward[:,padding:padding+matching_width]
        y,x = np.indices(disparity.shape)
        other_x = np.rint(x-disparity).astype(int)
        bounds = (other_x>=0)&(other_x<matching_width)
        clipped = np.clip(other_x,0,matching_width-1)
        cycle_error = np.abs(disparity+backward[y,clipped+padding])
        valid = ((disparity>minimum)&(disparity<minimum+disparity_count-1)
                 & (np.abs(disparity)>1)&bounds&(cycle_error<consistency_px)
                 & (masks[0]>0)&(masks[1][y,clipped]>0))
        appearance = np.mean(np.abs(images[0].astype(float)-images[1][y,clipped].astype(float)),axis=2)
        valid &= cv2.GaussianBlur(appearance,(5,5),0)<appearance_error
        colors = images[0][:,:,::-1]
        if vertical:
            disparity=disparity.T;valid=valid.T;colors=colors.transpose(1,0,2)
        xyz = cv2.reprojectImageTo3D(disparity,Q)
        valid &= np.isfinite(xyz).all(axis=2)&(xyz[:,:,2]>0)
        return dict(xyz=xyz,valid=valid,rgb=colors,rectification=R1,
                    disparity=disparity,cycle_error=cycle_error.T if vertical else cycle_error)

    @staticmethod
    def mesh_from_depth(xyz, valid, step=2, max_depth_jump=.03):
        """Join neighboring valid pixels, rejecting depth jumps and long edges.

        max_depth_jump is a fraction of median depth. No triangles bridge holes
        or depth discontinuities. Returns vertices, triangle indices and pixels.
        """
        if step<1:
            raise ValueError("Mesh sampling step must be positive.")
        grid=xyz[::step,::step]
        good=valid[::step,::step].copy()
        index=np.full(good.shape,-1,dtype=np.int32)
        index[good]=np.arange(good.sum())
        vertices=grid[good]
        yy,xx=np.indices(good.shape)
        pixels=np.c_[yy[good]*step,xx[good]*step]
        if not len(vertices):
            return vertices,np.empty((0,3),np.int32),pixels
        cells=[np.stack([index[:-1,:-1],index[:-1,1:],index[1:,:-1]],axis=-1),
               np.stack([index[:-1,1:],index[1:,1:],index[1:,:-1]],axis=-1)]
        faces=np.concatenate([cell.reshape(-1,3) for cell in cells])
        faces=faces[(faces>=0).all(axis=1)]
        if len(faces):
            triangles=vertices[faces]
            limit=max(float(np.median(vertices[:,2]))*max_depth_jump,1e-6)
            jumps=np.ptp(triangles[:,:,2],axis=1)
            edges=np.stack([triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0],
                            triangles[:,2]-triangles[:,1]],axis=1)
            valid_faces=(jumps<limit)&(np.linalg.norm(edges,axis=2).max(axis=1)<limit*2)
            faces=faces[valid_faces]
        return vertices,faces,pixels

    def reconstruct_pair(self, video_path, sparse_result, frame1=None, frame2=None, mesh_step=2):
        """Build an actual dense cloud and a partial surface from two posed views."""
        if frame1 is None or frame2 is None:
            frame1,frame2=sparse_result['seed_frames']
        poses=sparse_result['poses']
        pose1,pose2=poses[frame1],poses[frame2]
        images=[];masks=[]
        capture=cv2.VideoCapture(str(video_path))
        try:
            for frame in [frame1,frame2]:
                capture.set(cv2.CAP_PROP_POS_FRAMES,frame)
                ok,image=capture.read()
                if not ok:
                    raise ValueError(f"Cannot read frame {frame}.")
                observations=self.sparse.frames[frame]
                center=observations[['x_px','y_px']].median().to_numpy()
                mask,_=PointTracker._bottle_mask(image,center)
                if not mask.any():
                    raise ValueError(f"Bottle region unavailable at frame {frame}.")
                images.append(image);masks.append(mask)
        finally:
            capture.release()
        rotation=pose2[:,:3]@pose1[:,:3].T
        translation=pose2[:,3]-rotation@pose1[:,3]
        depth=self.stereo_depth(*images,*masks,rotation,translation)
        # Anchor the broad depth envelope to opaque red measurements; reject far
        # refracted background that can otherwise be mistaken for bottle depth.
        hsv=cv2.cvtColor(depth['rgb'][:,:,::-1],cv2.COLOR_BGR2HSV)
        red=((hsv[:,:,0]<12)|(hsv[:,:,0]>168))&(hsv[:,:,1]>90)
        anchor=depth['xyz'][:,:,2][depth['valid']&red]
        if len(anchor)>100:
            center_depth=np.median(anchor)
            depth['valid'] &= (depth['xyz'][:,:,2]>center_depth*.75)&(depth['xyz'][:,:,2]<center_depth*1.25)
        if depth['valid'].sum()<300:
            raise ValueError(f"Only {depth['valid'].sum()} stereo-consistent pixels in frames {frame1}/{frame2}.")
        vertices,faces,pixels=self.mesh_from_depth(depth['xyz'],depth['valid'],step=mesh_step)
        # Undo rectification and the first camera extrinsics: all measurements
        # now share the sparse component's world frame and baseline scale.
        def world(points):
            return (points@depth['rectification']-pose1[:,3])@pose1[:,:3]
        cloud=world(depth['xyz'][depth['valid']])
        mesh=world(vertices)
        mesh_rgb=depth['rgb'][pixels[:,0],pixels[:,1]]
        result=dict(points=cloud,colors=depth['rgb'][depth['valid']],
                    vertices=mesh,faces=faces,vertex_colors=mesh_rgb,
                    frames=(frame1,frame2),camera_source=self.sparse.camera_source,
                    partial=True)
        print(f"Dense frames {frame1}/{frame2}: {len(cloud):,} points, {len(faces):,} measured surface triangles.")
        return result

    def reconstruct_video(self, video_path, sparse_video, keyframe_step=15, voxel_fraction=.001):
        """Dense stereo across registered keyframes, keeping map components separate.

        Every connected map is considered. Sampling controls stereo cost; failed
        pairs are retained as failures, not filled. This is not global meshing or
        joint bundle adjustment. Triangles remain local measured surface patches.
        """
        if keyframe_step<1 or voxel_fraction<=0:
            raise ValueError("Keyframe step and voxel fraction must be positive.")
        components=[];failures=[]
        for component_index,component in enumerate(sparse_video['components']):
            frames=sorted(component['poses'])
            pairs={tuple(component['seed_frames'])}
            for a in frames[::keyframe_step]:
                candidates=[]
                for b in frames:
                    if not 8<=abs(b-a)<=40:
                        continue
                    ids,p,q=self.sparse.get_correspondences(a,b)
                    if len(ids)<8:
                        continue
                    angles=self.sparse._ray_angle(component['poses'][a],component['poses'][b],p,q)
                    median=float(np.median(angles))
                    if 1.5<median<18:
                        candidates.append((abs(median-5),b))
                if candidates:
                    pairs.add((a,min(candidates)[1]))
            patches=[]
            for a,b in sorted(pairs):
                try:
                    patches.append(self.reconstruct_pair(video_path,component,a,b))
                except (ValueError,cv2.error) as error:
                    failures.append(dict(component=component_index,frames=(a,b),reason=str(error)))
            if not patches:
                continue
            points=np.vstack([p['points'] for p in patches]);colors=np.vstack([p['colors'] for p in patches])
            # Voxel averaging reduces repeated samples without changing map scale.
            span=np.percentile(points,98,axis=0)-np.percentile(points,2,axis=0)
            size=max(np.linalg.norm(span)*voxel_fraction,1e-8)
            keys=np.floor(points/size).astype(np.int64)
            _,inverse=np.unique(keys,axis=0,return_inverse=True)
            counts=np.bincount(inverse)
            fused=np.column_stack([np.bincount(inverse,weights=points[:,j])/counts for j in range(3)])
            rgb=np.column_stack([np.bincount(inverse,weights=colors[:,j])/counts for j in range(3)]).astype(np.uint8)
            vertices=[];faces=[];vertex_colors=[];offset=0
            for patch in patches:
                vertices.append(patch['vertices']);faces.append(patch['faces']+offset)
                vertex_colors.append(patch['vertex_colors']);offset+=len(patch['vertices'])
            components.append(dict(points=fused,colors=rgb,vertices=np.vstack(vertices),
                                   faces=np.vstack(faces),vertex_colors=np.vstack(vertex_colors),
                                   component=component_index,frames=frames,partial=True))
        if not components:
            raise ValueError("No registered map supported reliable dense stereo.")
        result=dict(components=components,failed_pairs=failures,partial=True)
        print(f"Dense video: {len(components)} separate maps; {len(failures)} rejected stereo pairs.")
        return result

    @staticmethod
    def compare(two_view, video):
        """Keep counts/coverage in memory; increased density is not proof of accuracy."""
        maps=video['components']
        return dict(two_view_points=len(two_view['points']),
                    two_view_triangles=len(two_view['faces']),
                    video_separate_maps=len(maps),
                    video_points=sum(len(m['points']) for m in maps),
                    video_local_triangles=sum(len(m['faces']) for m in maps),
                    rejected_stereo_pairs=len(video['failed_pairs']),
                    complete_single_object=False)

    def show(self, result, surface=False, size=560, rotation_frames=24, largest_only=True):
        """Embed the measured cloud or colored partial mesh on a white canvas.

        A modest angle sweep reveals depth without implying an unseen backside
        has been reconstructed. Colors come from the actual video, not a model.
        """
        maps=result.get('components',[result])
        if largest_only:
            maps=[max(maps,key=lambda m:len(m['points']))]
        for component in maps:
            xyz=component['vertices'] if surface else component['points']
            rgb=component['vertex_colors'] if surface else component['colors']
            faces=component['faces']
            if surface and not len(faces):
                raise ValueError("No triangles passed surface continuity checks.")
            xyz=xyz.astype(float,copy=True)
            xyz-=(xyz.max(axis=0)+xyz.min(axis=0))/2
            scale=size*.42/max(np.linalg.norm(xyz,axis=1).max(),1e-8)
            frames=[]
            # Downsample only the display of very large clouds; retain all data.
            selection=np.arange(len(xyz)) if len(xyz)<=35000 else np.linspace(0,len(xyz)-1,35000,dtype=int)
            angles=np.r_[np.linspace(-.5,.5,rotation_frames//2),np.linspace(.5,-.5,rotation_frames//2)]
            for angle in angles:
                R=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
                rotated=xyz@R.T;pixels=rotated[:,:2]*scale+size/2
                canvas=Image.new('RGB',(size,size),'white');draw=ImageDraw.Draw(canvas)
                if surface:
                    # Painter rendering of local measured triangles; no hole filling.
                    z=rotated[faces,2].mean(axis=1)
                    colors=rgb[faces].mean(axis=1).astype(np.uint8)
                    for i in np.argsort(z)[::-1]:
                        draw.polygon([tuple(p) for p in pixels[faces[i]]],fill=tuple(int(v) for v in colors[i]))
                else:
                    order=selection[np.argsort(rotated[selection,2])[::-1]]
                    for i in order:
                        x,y=pixels[i];draw.ellipse((x-1,y-1,x+1,y+1),fill=tuple(int(v) for v in rgb[i]))
                frames.append(canvas)
            output=io.BytesIO()
            frames[0].save(output,format='GIF',save_all=True,append_images=frames[1:],duration=110,loop=0,disposal=2)
            encoded=base64.b64encode(output.getvalue()).decode('ascii')
            label=(f"Partial measured surface: {len(faces):,} triangles" if surface else
                   f"Dense point cloud: {len(component['points']):,} points")
            display(HTML(f'<div>{label}</div><img src="data:image/gif;base64,{encoded}" '
                         f'width="{size}" height="{size}" '
                         f'alt="Measured partial {"surface" if surface else "point cloud"} reconstruction" />'))
