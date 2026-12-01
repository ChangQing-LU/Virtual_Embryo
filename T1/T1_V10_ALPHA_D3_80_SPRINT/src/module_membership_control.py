from common import *
import gene_module_variogram as M
from train_candidates import freeze_model
def main():
    window='H2';U=unit(window);folder=ROOT/'experiments'/window
    space=core.arrays(folder/'SOURCE_SPACE.npz');d3=read_model(window)
    model=M.fit(U,window,space,d3['features'],shuffle_membership=True)
    freeze_model(folder/'SHUFFLED_MEMBERSHIP_MODEL.npz',model)
    a=core.arrays(folder/'BASE.npz');p,tr=M.apply(a['prediction'],U['raw_labels'][a['rows']],model,'BLOCK_COV')
    packet(window,'MODULE_MEMBERSHIP_CONTROL',p,a['rows'],U,dict(**tr,
        negative_control='Fixed-seed module-membership permutation followed by complete source-only parameter refit. All gene coordinates remain correct.',
        parameter_permutation_control_not_equivalent=True,shuffled_model_SHA=sha(folder/'SHUFFLED_MEMBERSHIP_MODEL.npz')))
    save(folder/'MEMBERSHIP_CONTROL_COMPLETE.json',dict(status='EXECUTED',target_used_for_fitting=False,
        reason='Old SHUFFLED_MODULE mismatches parameter identities; retained as stress control, valid regroup-and-refit control added'))
if __name__=='__main__':
    with lock():main()
