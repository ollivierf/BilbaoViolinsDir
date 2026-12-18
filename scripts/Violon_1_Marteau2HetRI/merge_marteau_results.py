import argparse
import numpy as np
import os, sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_dir', type=str, required=True)
    parser.add_argument('--nb_violins', type=int, default=6)
    args = parser.parse_args()

    project_dir = args.project_dir
    nb_violins = args.nb_violins
    
    tmp_dir = os.path.join(project_dir, 'results/tmp_marteau2hetri')
    
    # We need to assemble arrays of shape (NbViol, ...)
    # Load first file to get shapes
    try:
        first_file = np.load(os.path.join(tmp_dir, f'Violin_0.npz'))
    except FileNotFoundError:
        print("Error: Could not find Violin_0.npz.")
        sys.exit(1)
        
    keys_to_merge = ['Shh', 'Srr', 'Smm', 'Shr', 'Shm', 'Srm', 
                    'Cohr', 'Cohm', 'Corm', 'Hhr', 'Hhm', 'Hrm',
                    'RIhr', 'RIhm', 'RIrm', 'FramesHmr', 'FramesMcr', 'FramesMms']
    
    merged = {k: [] for k in keys_to_merge}
    
    for v_idx in range(nb_violins):
        fpath = os.path.join(tmp_dir, f'Violin_{v_idx}.npz')
        if not os.path.exists(fpath):
            print(f"Error: Missing {fpath}")
            sys.exit(1)
            
        data = np.load(fpath)
        for k in keys_to_merge:
            merged[k].append(data[k])
            
    # Convert lists to arrays. This adds the (NbViol, ...) dimension.
    for k in keys_to_merge:
        merged[k] = np.array(merged[k])
        
    print(f"FramesHmr shape: {merged['FramesHmr'].shape}")
    print(f"Shh shape: {merged['Shh'].shape}")
    
    Fe = 50000
    WinLen = 10000
    frq = np.fft.rfftfreq(WinLen, 1/Fe)
    
    out_file = os.path.join(project_dir, 'results/ViolinsFRFsAndRIs.npz')
    np.savez(out_file, 
            frq=frq,
            Shh=merged['Shh'], Srr=merged['Srr'], Smm=merged['Smm'],
            Shr=merged['Shr'], Shm=merged['Shm'], Srm=merged['Srm'],
            Cohr=merged['Cohr'], Cohm=merged['Cohm'], Corm=merged['Corm'],
            Hhr=merged['Hhr'], Hhm=merged['Hhm'], Hrm=merged['Hrm'],
            RIhr=merged['RIhr'], RIhm=merged['RIhm'], RIrm=merged['RIrm'])
            
    print(f"Successfully saved {out_file}.")
    
    # We could also save an aggregated Frames file or something if needed, but the original logic just saved the FRFs and RIs.

if __name__ == "__main__":
    main()
