import unittest
import torch
from tools.continue_final_only_sampling import resume_metadata, select_candidate


def state(epoch):
    updates=(epoch+1)*404
    return dict(last_epoch=epoch,model={'w':torch.ones(1)},ema={'module':{'w':torch.ones(1)},'updates':updates},
                optimizer={'state':{0:{'step':torch.tensor(updates-9)}},'param_groups':[{}]},
                scaler={'scale':256.},lr_scheduler={'last_epoch':epoch+1},
                lr_warmup_scheduler={'last_step':500,'warmup_duration':500})


class ResumeTests(unittest.TestCase):
    def test_restart_after_epoch82_keeps_original120_endpoint_and_counters(self):
        checkpoint=state(81)
        checkpoint.update(checkpoint_role='final_only_sampling_continuation',epoch=81,
            completed_epochs=82,source_completed_epochs=80,continued_epochs=2,
            continuation_optimizer_updates=808,continuation_skipped_updates=0)
        metadata=resume_metadata(checkpoint)
        self.assertEqual(metadata['start_epoch'],82)
        self.assertEqual(metadata['end_epoch_exclusive'],120)
        self.assertEqual(metadata['carried_updates'],808)
        self.assertEqual(metadata['carried_skips'],0)
        checkpoint=state(82)
        checkpoint.update(checkpoint_role='final_only_sampling_continuation',epoch=82,
            completed_epochs=83,source_completed_epochs=80,continued_epochs=3,
            continuation_optimizer_updates=1212,continuation_skipped_updates=0)
        metadata=resume_metadata(checkpoint)
        self.assertEqual(metadata['end_epoch_exclusive']-metadata['start_epoch'],37)
        self.assertEqual(metadata['carried_updates'],1212)
        checkpoint['continued_epochs']=4
        with self.assertRaises(ValueError):
            resume_metadata(checkpoint)

    def test_continuation_keeps_restored_learning_rates_and_scheduler(self):
        from tools.continue_final_only_sampling import preserve_learning_rates
        from types import SimpleNamespace
        params=[torch.nn.Parameter(torch.ones(1)),torch.nn.Parameter(torch.ones(1))]
        optimizer=torch.optim.AdamW([{'params':[params[0]],'lr':1.25e-5},
                                     {'params':[params[1]],'lr':2.5e-4}])
        scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=[500],gamma=.1)
        before=scheduler.state_dict().copy()
        warmup=SimpleNamespace(finished=lambda:True,warmup_end_values=[1.25e-5,2.5e-4])
        result=preserve_learning_rates(optimizer,scheduler,warmup)
        self.assertEqual(result['factor'],1.)
        self.assertEqual(result['before'],[1.25e-5,2.5e-4])
        self.assertEqual(result['after'],result['before'])
        self.assertEqual(scheduler.state_dict(),before)
        self.assertEqual(warmup.warmup_end_values,[1.25e-5,2.5e-4])

    def test_epoch80_is_exactly_40_more(self):
        r=resume_metadata(state(79))
        self.assertEqual((r['start_epoch'],r['end_epoch_exclusive']),(80,120))
        self.assertEqual(r['skipped_updates'],9)

    def test_earlier_complete_state_is_explicit_not_relabelled80(self):
        r=resume_metadata(state(77))
        self.assertEqual((r['start_epoch'],r['end_epoch_exclusive']),(78,118))
        chosen=select_candidate([dict(path='best',**r),dict(path='last',**resume_metadata(state(71)))])
        self.assertEqual(chosen['path'],'best')

    def test_evaluation_only_state_or_inconsistent_counters_rejected(self):
        with self.assertRaises(ValueError):
            resume_metadata(dict(model={'w':torch.ones(1)},epoch=79))
        bad=state(79);bad['ema']['updates']=31000
        with self.assertRaises(ValueError):
            resume_metadata(bad)


if __name__=='__main__':
    unittest.main()
