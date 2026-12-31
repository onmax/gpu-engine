ALTER TABLE `oauth_access_token` ADD `grant_id` text;--> statement-breakpoint
ALTER TABLE `oauth_access_token` ADD `act` text;--> statement-breakpoint
ALTER TABLE `oauth_access_token` ADD `access_token_claims` text;--> statement-breakpoint
ALTER TABLE `oauth_client` ADD `id_token_signed_response_alg` text;--> statement-breakpoint
ALTER TABLE `oauth_client` ADD `sector_identifier` text;--> statement-breakpoint
ALTER TABLE `oauth_client` ADD `expires_at` integer;--> statement-breakpoint
ALTER TABLE `oauth_client` ADD `frontchannel_logout_uri` text;--> statement-breakpoint
ALTER TABLE `oauth_client` ADD `frontchannel_logout_session_required` integer;--> statement-breakpoint
ALTER TABLE `oauth_client` ADD `require_pushed_authorization_requests` integer DEFAULT false;--> statement-breakpoint
ALTER TABLE `oauth_refresh_token` ADD `grant_id` text;--> statement-breakpoint
ALTER TABLE `oauth_refresh_token` ADD `acr` text;--> statement-breakpoint
ALTER TABLE `oauth_refresh_token` ADD `amr` text;--> statement-breakpoint
ALTER TABLE `oauth_resource` ADD `access_token_format` text;--> statement-breakpoint
CREATE INDEX `account_provider_account_idx` ON `account` (`provider_id`,`account_id`);--> statement-breakpoint
CREATE INDEX `invitation_inviterId_idx` ON `invitation` (`inviter_id`);--> statement-breakpoint
CREATE INDEX `invitation_email_status_idx` ON `invitation` (`email`,`status`);--> statement-breakpoint
CREATE INDEX `invitation_lower_email_status_expires_idx` ON `invitation` (lower(email),`status`,`expires_at`);--> statement-breakpoint
CREATE INDEX `invitation_org_status_expires_idx` ON `invitation` (`organization_id`,`status`,`expires_at`);--> statement-breakpoint
CREATE INDEX `member_userId_organizationId_idx` ON `member` (`user_id`,`organization_id`);--> statement-breakpoint
CREATE INDEX `oauthAccessToken_grantId_idx` ON `oauth_access_token` (`grant_id`);--> statement-breakpoint
CREATE INDEX `oauthClient_createdAt_idx` ON `oauth_client` (`created_at`);--> statement-breakpoint
CREATE INDEX `oauthConsent_userId_clientId_idx` ON `oauth_consent` (`user_id`,`client_id`);--> statement-breakpoint
CREATE INDEX `session_expiresAt_idx` ON `session` (`expires_at`);--> statement-breakpoint
CREATE INDEX `session_active_organization_idx` ON `session` (`active_organization_id`) WHERE active_organization_id IS NOT NULL;--> statement-breakpoint
CREATE INDEX `user_createdAt_idx` ON `user` (`created_at`);--> statement-breakpoint
CREATE INDEX `verification_expiresAt_idx` ON `verification` (`expires_at`);--> statement-breakpoint
CREATE INDEX `vitehub_comment_messages_author_created` ON `vitehub_comment_messages` (`author_id`,`created_at`,`id`);--> statement-breakpoint
CREATE INDEX `vitehub_comment_messages_attachments` ON `vitehub_comment_messages` (`id`,`thread_id`,`attachments`) WHERE attachments <> '[]';--> statement-breakpoint
CREATE INDEX `vitehub_comment_threads_updated` ON `vitehub_comment_threads` (`updated_at`,`id`);--> statement-breakpoint
CREATE INDEX `vitehub_comment_threads_scope_updated` ON `vitehub_comment_threads` (`scope`,`updated_at`,`id`);--> statement-breakpoint
CREATE INDEX `vitehub_comment_threads_subject_updated` ON `vitehub_comment_threads` (`subject_kind`,`subject_id`,`updated_at`,`id`);--> statement-breakpoint
CREATE INDEX `vitehub_comment_threads_scope_subject_updated` ON `vitehub_comment_threads` (`scope`,`subject_kind`,`subject_id`,`updated_at`,`id`);--> statement-breakpoint
CREATE INDEX `vitehub_comment_threads_author_updated` ON `vitehub_comment_threads` (`author_id`,`updated_at`,`id`);