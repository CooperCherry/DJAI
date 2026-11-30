"""DJAI presentation demos. Run in the original project's Python environment."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Audio, display


def prepare(source, namespace, playlist='music2'):
    """Rebuild analysis/planning definitions using the supplied implementation notebook.
    Loads the existing trained checkpoint; never trains or runs arrangement search.
    Source must be a trusted local copy of the supplied notebook.
    """
    cells = json.loads(Path(source).read_text(encoding='utf-8'))['cells']
    def run(i):
        s = ''.join(cells[i]['source'])
        if i == 2:
            s = s.replace('"music2"', repr(playlist)).replace('"music1"', repr(playlist))
        exec(compile(s, f'{source}:cell{i}', 'exec'), namespace)
    for i in [2,4,5,7,8,9,10,11,12,13,14,15,16,17,18,20,24,25,27,28,36,37,38,39,41,42]:
        run(i)
    exec('''checkpoint = torch.load(RUN_DIR / "models" / "djai_vae_v1.pt", map_location=DEVICE, weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
history = checkpoint["history"]
assert checkpoint["validation_song"] == validation_song, "Checkpoint playlist mismatch"
''', namespace)
    for i in [55,58,59,60,62,63,65,66,67,69,70,71,72,74,76,77,79,82,85,86,89,90,93,94]:
        run(i)
    for i in range(95,177):
        if cells[i]['cell_type']=='code': run(i)
    for i in range(204,211): run(i)
    return Demos(namespace)

class Demos:
    def __init__(self, ns): self.n = ns
    def song_segments(self, song_id=None):
        import soundfile as sf
        ss = self.n['segments']; song_id = song_id or ss[0].song_id
        ss = sorted([s for s in ss if s.song_id==song_id], key=lambda s:s.start_time)
        y,sr=sf.read(ss[0].audio_path,always_2d=True,dtype='float32')
        print(song_id); display(Audio(y.T,rate=sr))
        ix=np.linspace(0,len(ss)-1,min(3,len(ss)),dtype=int)
        step=max(1,len(y)//150000); t=np.arange(0,len(y),step)/sr
        fig,ax=plt.subplots(figsize=(12,3)); ax.plot(t,y[::step].mean(axis=1),lw=.5)
        for j,s in enumerate(ss):
            ax.axvspan(s.start_time,s.end_time,alpha=.25 if j in ix else .06)
            if j in ix: ax.text(s.start_time, .85, str(j+1),transform=ax.get_xaxis_transform())
        ax.set(xlabel='Original song time (s)',ylabel='Amplitude',title='Four-bar segment boundaries'); plt.show()
        for j in ix:
            s=ss[j]; print(f'Segment {j+1}: {s.start_time:.2f}–{s.end_time:.2f} s | RMS {s.energy:.3f}')
            display(Audio(y[round(s.start_time*sr):round(s.end_time*sr)].T,rate=sr))
    def pair(self):
        return self.n['arrangement_candidates'].sort_values('score',ascending=False).iloc[0]
    def clips(self,row):
        n=self.n; L=int(row.overlap_samples)
        a=n['load_synchronized_stereo'](row.from_song); b=n['load_synchronized_stereo'](row.to_song)
        u,v=int(row.from_sync_sample),int(row.to_sync_sample)
        return a[u:u+L],b[v:v+L]
    def instructions(self):
        n=self.n; return [i for i in n['generate_mixing_instructions'](n['ARRANGER_CFG'].overlap_samples) if i.bass_swap_bar in (None,4)]
    def play(self,y,scale=1):
        display(Audio((y*scale).T,rate=self.n['RENDER_SR'],normalize=False))
    def transition(self,row=None):
        row=self.pair() if row is None else row; a,b=self.clips(row)
        z=self.n['render_transition'](a,b,self.instructions()[0]); scale=.95/max(1,np.max(np.abs(a)),np.max(np.abs(b)),np.max(np.abs(z)))
        for y in (a,b,z): self.play(y,scale)
    def heuristic_examples(self):
        # Historical score selects the candidates; final renderer is held fixed.
        df=self.n['arrangement_candidates']; top=df.sort_values('legacy_score',ascending=False).iloc[0]
        pool=df[df.from_segment_id==top.from_segment_id].copy(); pool=pool[pool.legacy_score>=top.legacy_score-.03]
        pool=pool.sort_values('legacy_score',ascending=False).drop_duplicates('to_segment_id').head(3)
        ys=[self.n['render_transition'](*self.clips(r),self.instructions()[0]) for _,r in pool.iterrows()]
        scale=.95/max([1]+[float(np.max(np.abs(y))) for y in ys])
        for y in ys: self.play(y,scale)
    def final_mix(self):
        """Play the saved selected transitions in order, then the exported master."""
        root = Path(self.n['RENDER_OUTPUT_DIR'])
        master = root / 'DJAI_V1_Autonomous_Mix.wav'
        manifest = root / 'arrangement_transitions.csv'
        for path in (master, manifest):
            if not path.is_file():
                raise FileNotFoundError(f'Missing {path}. Run the original notebook through export first.')
        rows = pd.read_csv(manifest).sort_values('transition_number')
        files = [root / 'transitions' / f'Transition_{int(i):02d}.wav' for i in rows.transition_number]
        for path in files:
            if not path.is_file():
                raise FileNotFoundError(f'Missing exported transition: {path}')
        for i, path in zip(rows.transition_number, files):
            print(f'Transition {int(i)}')
            display(Audio(filename=str(path)))
        print('Complete mix')
        display(Audio(filename=str(master)))

    def pca(self):
        from sklearn.decomposition import PCA
        n=self.n; p=PCA(n_components=2); z=p.fit_transform(n['latent_embeddings']); ids=np.array(n['vae_song_ids']);
        fig,ax=plt.subplots(figsize=(9,6))
        for song in np.unique(ids):
            m=ids==song; ax.scatter(z[m,0],z[m,1],label=song,s=20,alpha=.75)
        ax.set(xlabel=f'PC1 ({p.explained_variance_ratio_[0]:.1%})',ylabel=f'PC2 ({p.explained_variance_ratio_[1]:.1%})',title='Learned segment embeddings');ax.legend(fontsize=7);plt.show()
    def reconstruction(self):
        n=self.n; torch=n['torch']; x=n['X_val'][:1].to(n['DEVICE']); n['model'].eval()
        with torch.no_grad(): mu,_=n['model'].encoder(x); y=n['model'].decoder(mu)
        a=x.cpu().numpy()[0,0];b=y.cpu().numpy()[0,0]
        fig,axes=plt.subplots(1,3,figsize=(12,4))
        for ax,v,title in zip(axes,[a,b,abs(a-b)],['Original','Decoded mean','Absolute error']):
            im=ax.imshow(v,origin='lower',aspect='auto',vmin=0,vmax=1);ax.set(title=title,xlabel='Normalized time frame')
        axes[0].set_ylabel('Mel band');fig.colorbar(im,ax=axes);plt.show()
    def training(self):
        h=self.n['history'];
        for key,label in [('recon','MSE'),('kl','KL divergence')]:
            plt.figure(figsize=(8,3));
            for split in ['train','val']: plt.plot(range(1,len(h[f'{split}_{key}'])+1),h[f'{split}_{key}'],label=split)
            plt.xlabel('Epoch');plt.ylabel(label);plt.legend();plt.show()
        plt.figure(figsize=(8,3));plt.plot(range(1,len(h['beta'])+1),h['beta']);plt.xlabel('Epoch');plt.ylabel('Beta');plt.show()
        plt.figure(figsize=(8,3));plt.bar(range(16),np.var(self.n['latent_embeddings'],axis=0));plt.axhline(.01,ls='--');plt.xlabel('Latent dimension');plt.ylabel('Variance of means');plt.show()
    def techniques(self,row=None):
        row=self.pair() if row is None else row; a,b=self.clips(row); n=self.n
        results=[(i,n['render_transition'](a,b,i)) for i in self.instructions()]
        scale=.95/max([1]+[float(np.max(np.abs(y))) for _,y in results])
        for i,y in results:
            print(i.technique.value, 'handoff bar:',i.bass_swap_bar);self.play(y,scale)
    def gains(self):
        n=self.n
        for i in self.instructions():
            a,b=n['generate_bass_gain_curves'](i); x=(np.arange(len(a))+.5)/4
            plt.figure(figsize=(7,2.5));plt.plot(x,a,label='Outgoing');plt.plot(x,b,label='Incoming');plt.title(f'{i.technique.value}: predicted bass gain');plt.xlabel('Overlap bar');plt.ylabel('Gain');plt.legend();plt.show()
        L=n['ARRANGER_CFG'].overlap_samples
        a,b=n['bass_swap_envelopes'](L,4);x=np.linspace(0,8,L)
        plt.figure(figsize=(7,3));plt.plot(x[::100],a[::100],label='Outgoing');plt.plot(x[::100],b[::100],label='Incoming');plt.title('Actual renderer: bass swap');plt.xlabel('Overlap bar');plt.ylabel('Gain');plt.legend();plt.show()
    def bass_prediction(self,row=None):
        n=self.n; r=self.pair() if row is None else row
        i=next(i for i in self.instructions() if i.technique==n['MixingTechnique'].BASS_SWAP)
        a=n['TransitionAction'](r.from_song,r.to_song,r.from_segment_id,r.to_segment_id,int(r.from_sync_sample),int(r.to_sync_sample),float(r.hybrid_score),float(r.bass_competition),i)
        p=n['predict_bass_outcome'](a);x=(np.arange(len(p['source_bass']))+.5)/4
        for keys,title in [(['source_bass','destination_bass'],'Original bass RMS'),(['outgoing_gain','incoming_gain'],'Predictive gains'),(['combined_bass','outgoing_bass','incoming_bass'],'Predicted bass RMS')]:
            plt.figure(figsize=(8,3));
            for k in keys:plt.plot(x,p[k],label=k)
            plt.title(title);plt.xlabel('Overlap bar');plt.legend();plt.show()
        display(n['evaluate_technique'](a))
    def search(self,widths=(1,5),opening=None):
        n=self.n; opening=opening or sorted(n['strategic_song_ids'])[0]; rows=[]
        for width in widths:
            # Clear caches before each run to reduce warm-cache timing bias.
            for f in list(n.values()):
                if hasattr(f,'cache_clear'): f.cache_clear()
            state=n['create_initial_planning_state'](opening)
            r=n['greedy_arrangement_search'](state,verbose=False) if width==1 else n['beam_arrangement_search'](state,beam_width=width,prune_techniques=False,verbose=False)
            s=r['final_state']; rows.append(dict(search='Greedy' if width==1 else f'Beam {width}',seconds=r['elapsed_seconds'],actions=r['total_actions_evaluated'],songs=len(s.song_history),complete=r['complete'],objective=r['cumulative_score'],mean_objective=r['cumulative_score']/max(1,len(s.transition_history)),order=' → '.join(s.song_history)))
        df=pd.DataFrame(rows);display(df)
        for key in ['seconds','actions','songs','mean_objective']:
            df.plot.bar(x='search',y=key,legend=False,title=key.replace('_',' ').title(),rot=0);plt.tight_layout();plt.show()
        return df
    def input_representation(self):
        n=self.n; s=n['segment_lookup'][n['vae_segment_ids'][0]]; librosa=n['librosa']
        y,sr=librosa.load(s.audio_path,sr=n['VAE_SR'],offset=s.start_time,duration=s.end_time-s.start_time)
        display(Audio(y,rate=sr));plt.figure(figsize=(9,2));plt.plot(np.arange(len(y))/sr,y);plt.xlabel('Seconds');plt.title('Segment waveform');plt.show()
        spec=librosa.amplitude_to_db(abs(librosa.stft(y,n_fft=n['N_FFT'],hop_length=n['HOP_LENGTH'])),ref=np.max)
        plt.figure(figsize=(9,3));plt.imshow(spec,origin='lower',aspect='auto',extent=[0,len(y)/sr,0,sr/2]);plt.colorbar(label='Relative dB');plt.ylabel('Hz');plt.xlabel('Seconds');plt.title('STFT magnitude (display scale)');plt.show()
        plt.figure(figsize=(9,3));plt.imshow(n['segment_to_spectrogram'](s),origin='lower',aspect='auto',vmin=0,vmax=1);plt.colorbar(label='Normalized intensity');plt.xlabel('Standardized time frame');plt.ylabel('Mel band');plt.title('Actual VAE input');plt.show()
