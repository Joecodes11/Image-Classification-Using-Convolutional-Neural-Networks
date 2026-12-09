AN2DL 2026-27 - Image classification

Contents
final-submission-convnext-s.ipynb
    Training notebook of the ConvNeXt pipeline (report E01-E05), in its final
    version (v21.1, E05): ConvNeXt-Small (convnext_small.fb_in22k_ft_in1k)
    with pseudo-labels, 5 folds. It runs end to end.

ConvNeXt-pipeline_experiment-log.ipynb
    Results of every experiment of the ConvNeXt pipeline in the report. 
    In some cases result files were lost due to Kaggle issues, in such cases only Leaderboard 
    scores are recorded. In cases where the run data was available, offline 
    scores are the out-of-fold f1 scores. 

ConvNeXt-pipeline_results/
    For each run that saved them: out-of-fold probabilities
    ({run}_oof.csv: image id, true label, probability of each class;
    {run}_teacher_oof.csv for the teachers), the submission
    ({run}_submission.csv), and for v6 its log.txt output.
    v21.1_test.csv holds the final model's test probabilities.
    student_fold1_v21p1.zip ... student_fold5_v21p1.zip: trained weights
    (state_dict) of the 5 ConvNeXt-Small students, one per fold, from a
    rerun of v21.1 with the same settings (the original run did not save
    its weights, so scores of the rerun can differ slightly by run-to-run
    noise). Saved with torch.save; load without unzipping:
        state = torch.load('ConvNeXt-pipeline_results/student_fold1_v21p1.zip',
                           map_location='cpu', weights_only=True)
        model.load_state_dict(state)   # model built as in the final notebook